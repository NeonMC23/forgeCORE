//! Real CUDA native paged-KV D2D copy, fork and COW validation (R14/Milestone B).

mod support;

use std::time::Duration;

use forge_core::model::set_log_quiet;
use forge_core::{
    BatchBuilder, Context, ContextOptions, DType, FlashAttnType, GpuBackend, GpuBuffer,
    GpuDeviceId, GpuError, GpuGgmlDeviceMappingState, GpuGgmlIntegrationStatus, GpuMemoryAccess,
    GpuOwnerRetirementOutcome, GpuOwnerRetirementQueue, GpuPagedKv, GpuPagedKvBlockDescriptor,
    GpuPagedKvCopyState, GpuPagedKvCowDestination, GpuPagedKvLayout, GpuRuntime, GpuScopeHealth,
    GpuSessionRetirementObservation, GpuStream, GpuStreamKind, GpuTransferDirection,
    GpuTransferRequest, MemoryMutationPolicy, Model, ModelLoadMode, ModelOptions,
    NativeStreamingResourceRef, PagedKvBlockId, PagedKvFormat, PagedKvLayout, SeqState, SplitMode,
    State, Tensor, CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION,
    CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION, CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION,
    CUDA_PAGED_KV_SCRATCH_POOL_CONTRACT_VERSION, GPU_SESSION_RETIREMENT_CONTRACT_VERSION,
    PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION,
};

fn mapped_cuda() -> (GpuRuntime, GpuDeviceId) {
    let runtime = GpuRuntime::new().expect("GPU runtime");
    let integration = runtime.ggml_integration().expect("integration");
    assert!(matches!(
        integration.status,
        GpuGgmlIntegrationStatus::NativeCudaAvailable { .. }
    ));
    let mapping = integration
        .mappings
        .iter()
        .find_map(|state| match state {
            GpuGgmlDeviceMappingState::Mapped(mapping) if mapping.backend == GpuBackend::Cuda => {
                Some(mapping)
            }
            _ => None,
        })
        .expect("mapped CUDA");
    let initialized = runtime
        .initialize_device(mapping.gpu_device)
        .expect("init CUDA");
    assert!(initialized.available);
    (runtime, mapping.gpu_device)
}

fn upload(runtime: &GpuRuntime, stream: &GpuStream, device: &GpuBuffer, bytes: &[u8]) {
    let mut host = runtime
        .allocate_host_pinned(device.device(), bytes.len() as u64)
        .expect("pinned upload");
    host.write_host(0, bytes).expect("host write");
    let transfer = runtime
        .submit_transfer(
            stream,
            GpuTransferRequest::between(&host, 0, device, 0, bytes.len() as u64),
        )
        .expect("submit H2D");
    assert!(transfer.wait().expect("wait H2D").completed);
    host.release().expect("release upload host");
}

fn download(runtime: &GpuRuntime, stream: &GpuStream, device: &GpuBuffer, bytes: usize) -> Vec<u8> {
    let host = runtime
        .allocate_host_pinned(device.device(), bytes as u64)
        .expect("pinned readback");
    let transfer = runtime
        .submit_transfer(
            stream,
            GpuTransferRequest::between(device, 0, &host, 0, bytes as u64),
        )
        .expect("submit D2H");
    assert!(transfer.wait().expect("wait D2H").completed);
    let mut out = vec![0u8; bytes];
    host.read_host(0, &mut out).expect("read readback");
    let mut host = host;
    host.release().expect("release readback host");
    out
}

fn f32_value(layer: u32, pos: u32, h: u32, d: u32, salt: u32) -> f32 {
    let raw = (layer * 97 + pos * 53 + h * 29 + d * 17 + salt * 31) % 101;
    raw as f32 / 50.0 - 1.0
}

fn open_model_paged_context_with_blocks(
    runtime: &GpuRuntime,
    device: GpuDeviceId,
    block_tokens: u32,
    blocks: &[(u64, u64)],
) -> (Context, Vec<(GpuBuffer, GpuBuffer)>) {
    set_log_quiet(true);
    let gpu_info = forge_core::enumerate_devices()
        .into_iter()
        .find(|info| {
            matches!(
                info.device_type,
                forge_core::DeviceType::Gpu | forge_core::DeviceType::Igpu
            )
        })
        .expect("gpu info");
    let mut model_opts = ModelOptions::default().without_cpu_weight_repacking();
    model_opts.load_mode = ModelLoadMode::MmapNoPrefetch;
    model_opts.gpu_layers = forge_core::GpuLayers::All;
    model_opts.split_mode = SplitMode::None;
    model_opts.devices = Some(vec![gpu_info]);
    let path = support::fixture_path("FORGE_TEST_MODEL", support::TINY_LLAMA);
    let model = Model::load_with_options(&path, &model_opts).expect("load model");
    let mut opts = ContextOptions::default();
    opts.n_ctx = 64;
    opts.n_batch = 16;
    opts.n_ubatch = 16;
    opts.n_seq_max = 4;
    opts.n_threads = 1;
    opts.n_threads_batch = 1;
    opts.flash_attn = FlashAttnType::Disabled;
    opts.type_k = DType::F16;
    opts.type_v = DType::F16;
    opts.paged_kv = true;
    let mut context = Context::open(&model, &opts).expect("open context");
    let layout = GpuPagedKvLayout {
        n_layer: 1,
        n_head: model.n_head().unwrap(),
        n_head_kv: model.n_head_kv().unwrap(),
        head_dim_k: model.n_embd().unwrap() / model.n_head().unwrap(),
        head_dim_v: model.n_embd().unwrap() / model.n_head().unwrap(),
        block_tokens,
        dtype_k: DType::F16,
        dtype_v: DType::F16,
    };
    let derived = layout.validate().unwrap();
    context
        .gpu_paged_kv_open(runtime, device, layout)
        .expect("open model paged KV");
    let mut owners = Vec::new();
    for &(block_id, resource_id) in blocks {
        let owner_k = runtime
            .allocate_device(device, derived.block_bytes_k)
            .unwrap();
        let owner_v = runtime
            .allocate_device(device, derived.block_bytes_v)
            .unwrap();
        let view_k = owner_k
            .device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)
            .unwrap();
        let view_v = owner_v
            .device_view(0, derived.block_bytes_v, GpuMemoryAccess::ReadWrite)
            .unwrap();
        context
            .gpu_paged_kv_register_block(
                view_k,
                view_v,
                GpuPagedKvBlockDescriptor::new(resource_id, 1, block_id, 1, false),
            )
            .unwrap();
        owners.push((owner_k, owner_v));
    }
    (context, owners)
}

#[test]
#[ignore = "requires CUDA native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_paged_kv_d2d_copy_and_stream_ordering() {
    assert_eq!(CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION, 1);
    let (runtime, device) = mapped_cuda();
    let layout = GpuPagedKvLayout {
        n_layer: 1,
        n_head: 2,
        n_head_kv: 1,
        head_dim_k: 8,
        head_dim_v: 8,
        block_tokens: 2,
        dtype_k: DType::F32,
        dtype_v: DType::F32,
    };
    let derived = layout.validate().unwrap();
    let mut gpu = GpuPagedKv::open(&runtime, device, layout).expect("open paged");
    let stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("stream");
    let mut owners = Vec::new();
    for (index, (block_id, resource_id)) in [(10u64, 1001u64), (20u64, 1002u64), (30u64, 1003u64)]
        .into_iter()
        .enumerate()
    {
        let owner_k = runtime
            .allocate_device(device, derived.block_bytes_k)
            .unwrap();
        let owner_v = runtime
            .allocate_device(device, derived.block_bytes_v)
            .unwrap();
        let view_k = owner_k
            .device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)
            .unwrap();
        let view_v = owner_v
            .device_view(0, derived.block_bytes_v, GpuMemoryAccess::ReadWrite)
            .unwrap();
        gpu.register_block(
            view_k,
            view_v,
            GpuPagedKvBlockDescriptor::new(
                resource_id,
                1,
                block_id,
                1,
                index == 2, // block 30 immutable destination test
            ),
        )
        .expect("register block");
        owners.push((owner_k, owner_v));
    }
    let backend = gpu.session().backend().clone();
    let positions = [0i32, 1];
    let k_values: Vec<f32> = (0..2u32)
        .flat_map(|t| (0..8u32).map(move |d| f32_value(0, t, 0, d, 0)))
        .collect();
    let v_values: Vec<f32> = (0..2u32)
        .flat_map(|t| (0..8u32).map(move |d| f32_value(0, t, 0, d, 7)))
        .collect();
    let k_tensor = Tensor::from_f32(&backend, &[8, 1, 2], &k_values).unwrap();
    let v_tensor = Tensor::from_f32(&backend, &[8, 1, 2], &v_values).unwrap();
    // Store source values into block 10 (sequence 0).
    gpu.bind_sequence(0, 1, 0, &[10], 2).unwrap();
    gpu.store_layer(0, 0, &positions, &k_tensor, &v_tensor)
        .expect("store source block");
    gpu.synchronize().unwrap();

    // Destination block 20 starts unmapped; submit the D2D copy, then bind a
    // destination sequence to block 20 and queue attention on the ggml stream
    // waiting only on the copy completion fence.
    let stats_before = runtime.stats().unwrap();
    let scratch_before = gpu.scratch_pool_observation();
    assert_eq!(
        scratch_before.contract_version,
        CUDA_PAGED_KV_SCRATCH_POOL_CONTRACT_VERSION
    );
    assert_eq!(scratch_before.active_leases, 0);
    assert_eq!(scratch_before.cached_buffers, 0);
    let mut copy = gpu
        .copy_block(1001, 1, 1002, 1, &stream)
        .expect("submit D2D copy");
    assert_eq!(copy.state(), GpuPagedKvCopyState::Pending);
    let scratch_pending = gpu.scratch_pool_observation();
    assert_eq!(scratch_pending.active_leases, 2);
    assert_eq!(
        scratch_pending.active_capacity_bytes,
        derived.block_bytes_k + derived.block_bytes_v
    );
    assert_eq!(scratch_pending.cached_buffers, 0);
    assert_eq!(scratch_pending.allocation_requests, 2);
    gpu.bind_sequence(1, 1, 0, &[20], 2).unwrap();
    let obs = copy.observation().clone();
    assert!(obs.async_d2d);
    assert_eq!(obs.k_direction, GpuTransferDirection::DeviceToDevice);
    assert_eq!(obs.v_direction, GpuTransferDirection::DeviceToDevice);
    assert_eq!(obs.host_staging_bytes, 0);
    assert_eq!(
        obs.total_bytes,
        derived.block_bytes_k + derived.block_bytes_v
    );
    assert_eq!(
        obs.total_bytes,
        copy.observation().k_bytes + copy.observation().v_bytes
    );

    // Queue attention on the ggml stream after waiting on the copy's
    // completion fence; no global backend/device synchronization is used.
    let scale = 1.0f32 / 8.0f32.sqrt();
    let q_values = vec![0.25f32; 2 * 8];
    let q_tensor = Tensor::from_f32(&backend, &[8, 2, 1], &q_values).unwrap();
    gpu.session()
        .wait_for_fence(copy.completion_fence())
        .expect("ggml waits on copy fence");
    let output = gpu
        .attn_layer(0, &q_tensor, &[1], &[1], true, scale)
        .expect("attn after copy ordering");
    gpu.synchronize().unwrap();
    let got_attn = output.to_vec_f32().unwrap();
    // Expected attention over copied block 20 values (committed positions 0,1).
    let mut expected = [0.0f32; 2 * 8];
    let scores: Vec<f32> = (0..2usize)
        .map(|t| {
            let dot: f32 = (0..8usize).map(|d| 0.25f32 * k_values[t * 8 + d]).sum();
            dot * scale
        })
        .collect();
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = scores.iter().map(|s| (s - max).exp()).sum();
    for h in 0..2u32 {
        for d in 0..8u32 {
            let mut acc = 0.0f32;
            for pk in 0..2usize {
                let w = (scores[pk] - max).exp() / sum;
                acc += w * v_values[pk * 8 + d as usize];
            }
            expected[(h * 8 + d) as usize] = acc;
        }
    }
    let diff = got_attn
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff <= 1e-4, "attention over copied block diff={diff}");

    assert_eq!(
        copy.wait_timeout(Duration::from_secs(5)).unwrap(),
        GpuPagedKvCopyState::Completed
    );
    let scratch_completed = gpu.scratch_pool_observation();
    assert_eq!(scratch_completed.active_leases, 0);
    assert_eq!(scratch_completed.cached_buffers, 2);
    assert_eq!(
        scratch_completed.cached_bytes,
        derived.block_bytes_k + derived.block_bytes_v
    );
    assert_eq!(scratch_completed.allocation_requests, 2);
    assert_eq!(scratch_completed.reuse_count, 0);
    let (k_report, v_report) = copy.transfer_reports().unwrap();
    assert!(k_report.completed && v_report.completed);
    assert_eq!(k_report.direction, GpuTransferDirection::DeviceToDevice);
    assert_eq!(v_report.direction, GpuTransferDirection::DeviceToDevice);
    assert!(k_report.asynchronous && v_report.asynchronous);
    assert!(!k_report.pinned_host && !v_report.pinned_host);
    let stats_after = runtime.stats().unwrap();
    assert_eq!(stats_after.h2d_bytes, stats_before.h2d_bytes);
    assert_eq!(stats_after.d2h_bytes, stats_before.d2h_bytes);
    assert_eq!(stats_after.h2h_bytes, stats_before.h2h_bytes);
    assert_eq!(
        stats_after.d2d_bytes,
        stats_before.d2d_bytes + 2 * (derived.block_bytes_k + derived.block_bytes_v)
    );
    println!(
        "D2D copy evidence: bytes={} d2d_delta={} h2d_delta={} d2h_delta={} host_staging_bytes={} stream_ordering=event_fence",
        obs.total_bytes,
        stats_after.d2d_bytes - stats_before.d2d_bytes,
        stats_after.h2d_bytes - stats_before.h2d_bytes,
        stats_after.d2h_bytes - stats_before.d2h_bytes,
        obs.host_staging_bytes,
    );

    // Compare external destination bytes directly (test-only readback).
    let src_k = download(
        &runtime,
        &stream,
        &owners[0].0,
        derived.block_bytes_k as usize,
    );
    let dst_k = download(
        &runtime,
        &stream,
        &owners[1].0,
        derived.block_bytes_k as usize,
    );
    assert_eq!(src_k, dst_k);
    let src_v = download(
        &runtime,
        &stream,
        &owners[0].1,
        derived.block_bytes_v as usize,
    );
    let dst_v = download(
        &runtime,
        &stream,
        &owners[1].1,
        derived.block_bytes_v as usize,
    );
    assert_eq!(src_v, dst_v);
    drop(copy);

    // Negative copy validation: mapped or immutable destination rejected.
    let mapped = gpu.copy_block(1001, 1, 1002, 1, &stream).err().unwrap();
    assert!(matches!(mapped, GpuError::Busy(_)), "{mapped:?}");
    let immutable = gpu.copy_block(1001, 1, 1003, 1, &stream).err().unwrap();
    assert!(
        matches!(immutable, GpuError::Unsupported(_)),
        "{immutable:?}"
    );
    let same = gpu.copy_block(1001, 1, 1001, 1, &stream).err().unwrap();
    assert!(matches!(same, GpuError::InvalidArgument(_)), "{same:?}");

    // Release while copy pending: release source/destination blocks after
    // unbinding sequences, with destination release deferred by copy leases.
    gpu.unbind_sequence(0, 1).unwrap();
    gpu.unbind_sequence(1, 1).unwrap();
    // submit a copy from block 10 to block 20 again (both now unmapped).
    let mut pending = gpu
        .copy_block(1001, 1, 1002, 1, &stream)
        .expect("copy for release");
    let scratch_reused = gpu.scratch_pool_observation();
    assert_eq!(scratch_reused.active_leases, 2);
    assert_eq!(scratch_reused.cached_buffers, 0);
    assert_eq!(scratch_reused.allocation_requests, 2);
    assert_eq!(scratch_reused.reuse_count, 2);
    let (_, release_completion) = gpu
        .release_block_with_completion(1002, 1)
        .expect("release destination while copy pending");
    let waiting = release_completion.query();
    assert!(
        waiting.release_requested && !waiting.destroyed && waiting.deferred,
        "{waiting:?}"
    );
    assert_eq!(
        pending.wait_timeout(Duration::from_secs(5)).unwrap(),
        GpuPagedKvCopyState::Completed
    );
    // Dropping copy releases its leases, which lets deferred payload drop.
    drop(pending);
    let done = release_completion
        .wait_timeout(Duration::from_secs(5))
        .expect("destination destroyed after copy leases drop");
    assert!(done.destroyed);
    // Release remaining blocks.
    let lease = gpu
        .acquire_operation_lease(&[NativeStreamingResourceRef::new(1001, 1)])
        .unwrap();
    let release_src = gpu
        .release_block_with_completion(1001, 1)
        .expect("release source");
    assert!(release_src.0.deferred);
    drop(lease);
    assert!(
        release_src
            .1
            .wait_timeout(Duration::from_secs(5))
            .unwrap()
            .destroyed
    );
    let (_, c3) = gpu.release_block_with_completion(1003, 1).unwrap();
    assert!(c3.is_destroyed());
    let state = gpu.shutdown().unwrap();
    assert_eq!(state.registry.live_resources, 0);
    assert_eq!(state.registry.inflight_operations, 0);
    for (mut k, mut v) in owners {
        assert_eq!(k.info().unwrap().view_count, 0);
        assert_eq!(v.info().unwrap().view_count, 0);
        k.release().unwrap();
        v.release().unwrap();
    }
    let mut stream = stream;
    stream.release().unwrap();
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().unwrap();
}

#[test]
#[ignore = "requires CUDA native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_paged_kv_fork_cow_transaction_and_ownership() {
    let (runtime, device) = mapped_cuda();
    let layout = GpuPagedKvLayout {
        n_layer: 1,
        n_head: 2,
        n_head_kv: 1,
        head_dim_k: 8,
        head_dim_v: 8,
        block_tokens: 2,
        dtype_k: DType::F32,
        dtype_v: DType::F32,
    };
    let derived = layout.validate().unwrap();
    let mut gpu = GpuPagedKv::open(&runtime, device, layout).expect("open paged");
    let stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .unwrap();
    let mut owners = Vec::new();
    for (block_id, resource_id) in [(10u64, 1001u64), (20, 1002), (30, 1003), (40, 1004)] {
        let owner_k = runtime
            .allocate_device(device, derived.block_bytes_k)
            .unwrap();
        let owner_v = runtime
            .allocate_device(device, derived.block_bytes_v)
            .unwrap();
        let view_k = owner_k
            .device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)
            .unwrap();
        let view_v = owner_v
            .device_view(0, derived.block_bytes_v, GpuMemoryAccess::ReadWrite)
            .unwrap();
        gpu.register_block(
            view_k,
            view_v,
            GpuPagedKvBlockDescriptor::new(resource_id, 1, block_id, 1, false),
        )
        .unwrap();
        owners.push((owner_k, owner_v));
    }
    let backend = gpu.session().backend().clone();
    // Sequence 0 uses blocks 10 and 20; store 3 tokens (block10 positions 0,1; block20 position 2).
    gpu.bind_sequence(0, 1, 0, &[10, 20], 3).unwrap();
    let positions = [0i32, 1, 2];
    let k_values: Vec<f32> = (0..3u32)
        .flat_map(|t| (0..8u32).map(move |d| f32_value(0, t, 0, d, 0)))
        .collect();
    let v_values: Vec<f32> = (0..3u32)
        .flat_map(|t| (0..8u32).map(move |d| f32_value(0, t, 0, d, 7)))
        .collect();
    let k_tensor = Tensor::from_f32(&backend, &[8, 1, 3], &k_values).unwrap();
    let v_tensor = Tensor::from_f32(&backend, &[8, 1, 3], &v_values).unwrap();
    gpu.store_layer(0, 0, &positions, &k_tensor, &v_tensor)
        .unwrap();
    gpu.synchronize().unwrap();

    // Fork sequence 0 -> sequence 1 sharing blocks; fork failure rolls back.
    let fork = gpu.fork_sequence(0, 1, 1, 0).expect("fork sequence");
    assert_eq!(fork.block_ids, vec![10, 20]);
    assert_eq!(fork.committed_tokens, 3);
    assert_eq!(fork.generation, 1);
    let shared = gpu.shared_blocks().unwrap();
    assert_eq!(shared.len(), 2);
    assert!(shared.iter().all(|b| b.shared() && b.sequence_refs == 2));
    // Stale destination generation fails without modifying sequence 1.
    let stale = gpu.fork_sequence(0, 1, 2, 0).err().unwrap();
    assert!(matches!(stale, GpuError::StaleGeneration(_)), "{stale:?}");
    assert_eq!(gpu.sequence(1).unwrap().block_ids, vec![10, 20]);
    assert_eq!(gpu.sequence(1).unwrap().generation, 1);
    // Missing source fails.
    assert!(matches!(
        gpu.fork_sequence(9, 2, 1, 0),
        Err(GpuError::NotFound(_))
    ));

    // Shared blocks reject direct writes (both sequences) and release.
    let bad_k = Tensor::from_f32(&backend, &[8, 1, 1], &[0.0; 8]).unwrap();
    let bad_v = Tensor::from_f32(&backend, &[8, 1, 1], &[0.0; 8]).unwrap();
    assert!(matches!(
        gpu.store_layer(0, 0, &[0], &bad_k, &bad_v),
        Err(GpuError::Unsupported(_))
    ));
    assert!(matches!(
        gpu.store_layer(1, 0, &[0], &bad_k, &bad_v),
        Err(GpuError::Unsupported(_))
    ));
    assert!(matches!(gpu.release_block(1001, 1), Err(GpuError::Busy(_))));

    // Copy/COW submission failure rollback: a stream from another R12.0
    // runtime fails during D2D submission after planning; the original mapping
    // must remain unchanged and the spare destination stays unmapped/private.
    let foreign_runtime = GpuRuntime::new().expect("second runtime");
    let foreign_cpu = foreign_runtime
        .devices()
        .unwrap()
        .into_iter()
        .find(|d| d.backend == GpuBackend::Cpu)
        .unwrap()
        .id;
    let foreign_stream = foreign_runtime.default_stream(foreign_cpu).unwrap();
    let rollback = gpu
        .cow_prepare_write(
            0,
            &[0],
            &[GpuPagedKvCowDestination::new(10, 1004, 1)],
            1,
            &foreign_stream,
        )
        .expect_err("foreign runtime stream must fail D2D submission");
    assert!(
        matches!(rollback, GpuError::InvalidArgument(_)),
        "{rollback:?}"
    );
    assert_eq!(gpu.sequence(0).unwrap().block_ids, vec![10, 20]);
    assert_eq!(gpu.sequence(0).unwrap().generation, 1);
    assert_eq!(gpu.block_observation(1004, 1).unwrap().sequence_refs, 0);
    drop(foreign_stream);
    foreign_runtime.shutdown().unwrap();

    // COW prep for sequence 1 position 0 (shared block 10 -> spare block 30).
    let dest = [GpuPagedKvCowDestination::new(10, 1003, 1)];
    let stats_before = runtime.stats().unwrap();
    let cow = gpu
        .cow_prepare_write(1, &[0], &dest, 1, &stream)
        .expect("cow prepare");
    assert!(cow.changed);
    assert_eq!(cow.sequence.block_ids, vec![30, 20]);
    assert_eq!(cow.sequence.generation, 2);
    assert_eq!(cow.copied_blocks.len(), 1);
    assert_eq!(cow.copied_blocks[0].source_block_id, 10);
    assert_eq!(cow.copied_blocks[0].destination_block_id, 30);
    assert_eq!(cow.copied_blocks[0].host_staging_bytes, 0);
    assert_eq!(
        cow.bytes_copied,
        derived.block_bytes_k + derived.block_bytes_v
    );
    assert_eq!(cow.host_staging_bytes, 0);
    let stats_after = runtime.stats().unwrap();
    assert_eq!(stats_after.h2d_bytes, stats_before.h2d_bytes);
    assert_eq!(stats_after.d2h_bytes, stats_before.d2h_bytes);
    assert_eq!(
        stats_after.d2d_bytes,
        stats_before.d2d_bytes + 2 * cow.bytes_copied
    );
    println!(
        "Fork/COW evidence: fork_shared_refs={} cow_copied_blocks={} cow_bytes={} cow_d2d_delta={} host_staging_bytes={} seq1_gen_after={} subsequent_private_noop={}",
        shared.len(),
        cow.copied_blocks.len(),
        cow.bytes_copied,
        stats_after.d2d_bytes - stats_before.d2d_bytes,
        cow.host_staging_bytes,
        cow.sequence.generation,
        !gpu.cow_prepare_write(1, &[0], &[], 2, &stream).expect("noop").changed,
    );
    // Original sequence unchanged; block 20 still shared by both sequences.
    assert_eq!(gpu.sequence(0).unwrap().block_ids, vec![10, 20]);
    let shared_after = gpu.shared_blocks().unwrap();
    assert_eq!(shared_after.len(), 1);
    assert_eq!(shared_after[0].block_id, 20);
    assert_eq!(shared_after[0].sequence_refs, 2);
    let obs30 = gpu.block_observation(1003, 1).unwrap();
    assert_eq!(obs30.sequence_refs, 1);
    assert!(obs30.mutable_private());

    // COW copied the original K/V payload: attention on sequence 1 before write
    // matches attention on original sequence 0.
    let scale = 1.0f32 / 8.0f32.sqrt();
    let q_values = vec![0.25f32; 2 * 8];
    let q_tensor = Tensor::from_f32(&backend, &[8, 2, 1], &q_values).unwrap();
    let attn0_tensor = gpu
        .attn_layer(0, &q_tensor, &[2], &[0], true, scale)
        .unwrap();
    gpu.synchronize().unwrap();
    let attn0 = attn0_tensor.to_vec_f32().unwrap();
    let attn1_tensor = gpu
        .attn_layer(0, &q_tensor, &[2], &[1], true, scale)
        .unwrap();
    gpu.synchronize().unwrap();
    let attn1 = attn1_tensor.to_vec_f32().unwrap();
    let diff = attn0
        .iter()
        .zip(attn1.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff <= 1e-4, "COW copied payload attention diff={diff}");

    // Transactional failures preserve original mapping.
    let missing = gpu
        .cow_prepare_write(1, &[2], &[], 2, &stream)
        .expect_err("missing destination for shared block 20");
    assert!(
        matches!(missing, GpuError::InvalidArgument(_)),
        "{missing:?}"
    );
    assert_eq!(gpu.sequence(1).unwrap().block_ids, vec![30, 20]);
    assert_eq!(gpu.sequence(1).unwrap().generation, 2);
    let mapped_dest = gpu
        .cow_prepare_write(
            1,
            &[2],
            &[GpuPagedKvCowDestination::new(20, 1001, 1)],
            2,
            &stream,
        )
        .expect_err("destination is already mapped");
    assert!(matches!(mapped_dest, GpuError::Busy(_)), "{mapped_dest:?}");
    let stale_cow = gpu
        .cow_prepare_write(
            1,
            &[2],
            &[GpuPagedKvCowDestination::new(20, 1004, 1)],
            1,
            &stream,
        )
        .expect_err("stale sequence generation");
    assert!(
        matches!(stale_cow, GpuError::StaleGeneration(_)),
        "{stale_cow:?}"
    );
    assert_eq!(gpu.sequence(1).unwrap().block_ids, vec![30, 20]);

    // Write to the now-private block 30 succeeds; subsequent COW is a no-op.
    let new_k = Tensor::from_f32(&backend, &[8, 1, 1], &[0.5f32; 8]).unwrap();
    let new_v = Tensor::from_f32(&backend, &[8, 1, 1], &[-0.5f32; 8]).unwrap();
    let noop = gpu
        .cow_prepare_write(1, &[0], &[], 2, &stream)
        .expect("private block needs no COW");
    assert!(!noop.changed);
    assert!(noop.copied_blocks.is_empty());
    assert_eq!(noop.bytes_copied, 0);
    assert_eq!(noop.sequence.generation, 2);
    gpu.store_layer(1, 0, &[0], &new_k, &new_v)
        .expect("store private block");
    gpu.synchronize().unwrap();
    let attn1_after_tensor = gpu
        .attn_layer(0, &q_tensor, &[2], &[1], true, scale)
        .unwrap();
    gpu.synchronize().unwrap();
    let attn1_after = attn1_after_tensor.to_vec_f32().unwrap();
    let changed = attn0
        .iter()
        .zip(attn1_after.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        changed > 1e-3,
        "COW private write did not change sequence 1: {changed}"
    );
    let attn0_again_tensor = gpu
        .attn_layer(0, &q_tensor, &[2], &[0], true, scale)
        .unwrap();
    gpu.synchronize().unwrap();
    let attn0_again = attn0_again_tensor.to_vec_f32().unwrap();
    let original_diff = attn0
        .iter()
        .zip(attn0_again.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        original_diff <= 1e-4,
        "original sequence changed: {original_diff}"
    );

    // Release/fork lifecycle: block 20 still shared by sequences 0 and 1.
    assert!(matches!(gpu.release_block(1002, 1), Err(GpuError::Busy(_))));
    // Fork chain + unbind one sequence leaves the other references intact.
    gpu.fork_sequence(1, 2, 1, 0).expect("fork sequence 2");
    assert_eq!(gpu.sequence(2).unwrap().block_ids, vec![30, 20]);
    let obs20 = gpu.block_observation(1002, 1).unwrap();
    assert_eq!(obs20.sequence_refs, 3);
    gpu.unbind_sequence(2, 1).unwrap();
    assert_eq!(gpu.block_observation(1002, 1).unwrap().sequence_refs, 2);
    gpu.unbind_sequence(0, 1).unwrap();
    gpu.unbind_sequence(1, 2).unwrap();
    for (resource_id, _) in [(1001u64, 1), (1002, 1), (1003, 1), (1004, 1)] {
        let (_, completion) = gpu
            .release_block_with_completion(resource_id, 1)
            .expect("release block");
        assert!(
            completion
                .wait_timeout(Duration::from_secs(2))
                .unwrap()
                .destroyed
        );
    }
    let final_state = gpu.shutdown().unwrap();
    assert_eq!(final_state.registry.live_resources, 0);
    assert_eq!(final_state.registry.inflight_operations, 0);
    for (mut k, mut v) in owners {
        assert_eq!(k.info().unwrap().view_count, 0);
        assert_eq!(v.info().unwrap().view_count, 0);
        k.release().unwrap();
        v.release().unwrap();
    }
    let mut stream = stream;
    stream.release().unwrap();
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().unwrap();
}

#[test]
#[ignore = "requires CUDA native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_model_paged_kv_populated_fork() {
    assert_eq!(CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION, 1);
    set_log_quiet(true);
    let (runtime, device) = mapped_cuda();
    let gpu_info = forge_core::enumerate_devices()
        .into_iter()
        .find(|info| {
            matches!(
                info.device_type,
                forge_core::DeviceType::Gpu | forge_core::DeviceType::Igpu
            )
        })
        .expect("gpu info");
    let mut model_opts = ModelOptions::default().without_cpu_weight_repacking();
    model_opts.load_mode = ModelLoadMode::MmapNoPrefetch;
    model_opts.gpu_layers = forge_core::GpuLayers::All;
    model_opts.split_mode = SplitMode::None;
    model_opts.devices = Some(vec![gpu_info]);
    let path = support::fixture_path("FORGE_TEST_MODEL", support::TINY_LLAMA);
    let model = Model::load_with_options(&path, &model_opts).expect("load model");
    let vocab = model.vocab_size().unwrap();
    let mut opts = ContextOptions::default();
    opts.n_ctx = 64;
    opts.n_batch = 16;
    opts.n_ubatch = 16;
    opts.n_seq_max = 4;
    opts.n_threads = 1;
    opts.n_threads_batch = 1;
    opts.flash_attn = FlashAttnType::Disabled;
    opts.type_k = DType::F16;
    opts.type_v = DType::F16;
    opts.paged_kv = true;
    let mut baseline_opts = opts.clone();
    baseline_opts.paged_kv = false;
    baseline_opts.n_seq_max = 1;
    let mut baseline = Context::open(&model, &baseline_opts).expect("baseline context");
    let prompt = [1u32, 2, 3];
    let mut prompt_batch = BatchBuilder::new(vocab);
    for (index, &token) in prompt.iter().enumerate() {
        prompt_batch
            .push(token, index as u32, index + 1 == prompt.len())
            .expect("push prompt token");
    }
    baseline
        .decode(&prompt_batch.build().expect("prompt batch"))
        .expect("baseline prompt");
    let expected_prompt = baseline
        .logits(2)
        .expect("baseline prompt logits")
        .values()
        .to_vec();
    let mut next_batch = BatchBuilder::new(vocab);
    next_batch.push(4, 3, true).expect("push next token");
    baseline
        .decode(&next_batch.build().expect("next batch"))
        .expect("baseline next");
    let expected_next = baseline
        .logits(0)
        .expect("baseline next logits")
        .values()
        .to_vec();

    let layout = GpuPagedKvLayout {
        n_layer: model.n_layer().unwrap(),
        n_head: model.n_head().unwrap(),
        n_head_kv: model.n_head_kv().unwrap(),
        head_dim_k: model.n_embd().unwrap() / model.n_head().unwrap(),
        head_dim_v: model.n_embd().unwrap() / model.n_head().unwrap(),
        block_tokens: 2,
        dtype_k: DType::F16,
        dtype_v: DType::F16,
    };
    let derived = layout.validate().unwrap();
    let mut context = Context::open(&model, &opts).expect("open context");
    context.gpu_paged_kv_open(&runtime, device, layout).unwrap();
    let mut owners = Vec::new();
    for (block_id, resource_id) in [(10u64, 2101u64), (20, 2102), (30, 2103)] {
        let owner_k = runtime
            .allocate_device(device, derived.block_bytes_k)
            .unwrap();
        let owner_v = runtime
            .allocate_device(device, derived.block_bytes_v)
            .unwrap();
        let view_k = owner_k
            .device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)
            .unwrap();
        let view_v = owner_v
            .device_view(0, derived.block_bytes_v, GpuMemoryAccess::ReadWrite)
            .unwrap();
        context
            .gpu_paged_kv_register_block(
                view_k,
                view_v,
                GpuPagedKvBlockDescriptor::new(resource_id, 1, block_id, 1, false),
            )
            .unwrap();
        owners.push((owner_k, owner_v));
    }
    let mut stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .unwrap();
    context
        .gpu_paged_kv_bind_sequence(0, 1, 0, &[10, 20], 0)
        .expect("bind empty sequence 0");
    // Populate sequence 0 through the normal model-level paged decode path so
    // native cells/positions and block refs reflect a real prefill.
    let mut paged_prompt = BatchBuilder::new(vocab);
    for (index, &token) in prompt.iter().enumerate() {
        paged_prompt
            .push_on_sequences(token, index as u32, &[0], index + 1 == prompt.len())
            .expect("push paged prompt token");
    }
    context
        .decode(&paged_prompt.build().expect("paged prompt batch"))
        .expect("paged prompt decode");
    let paged_prompt_logits = context
        .logits(2)
        .expect("paged prompt logits")
        .values()
        .to_vec();
    context.synchronize();
    assert!(
        paged_prompt_logits
            .iter()
            .zip(expected_prompt.iter())
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max)
            <= 2e-3
    );
    let source_before = context.gpu_paged_kv_sequence(0).expect("source sequence");
    assert_eq!(source_before.generation, 1);
    assert_eq!(source_before.committed_tokens, 3);
    assert_eq!(source_before.block_ids, vec![10, 20]);

    // Provider-owned populated fork: shares the exact source table with a new
    // destination generation and copies source cell membership/positions.
    let fork = context
        .gpu_paged_kv_fork_sequence(0, 1, 7, 0)
        .expect("populated native fork");
    assert_eq!(fork.sequence, 1);
    assert_eq!(fork.generation, 7);
    assert_eq!(fork.committed_tokens, 3);
    assert_eq!(fork.capacity_tokens, 4);
    assert_eq!(fork.block_ids, vec![10, 20]);
    let shared = context.gpu_paged_kv_shared_blocks().unwrap();
    assert_eq!(shared.len(), 2);
    assert!(shared
        .iter()
        .all(|block| block.shared() && block.sequence_refs == 2));
    let source_after = context.gpu_paged_kv_sequence(0).expect("source after fork");
    assert_eq!(source_after.block_ids, vec![10, 20]);
    assert_eq!(source_after.generation, 1);
    assert_eq!(source_after.committed_tokens, 3);

    // Validation failure leaves both native table and mirror unchanged.
    let stale = context
        .gpu_paged_kv_fork_sequence(0, 1, 8, 0)
        .expect_err("stale destination generation");
    assert!(matches!(stale, GpuError::StaleGeneration(_)), "{stale:?}");
    let destination = context.gpu_paged_kv_sequence(1).expect("destination");
    assert_eq!(destination.generation, 7);
    assert_eq!(destination.block_ids, vec![10, 20]);
    assert_eq!(destination.committed_tokens, 3);

    // A shared mutable block still requires COW before writes; unshare block
    // 20 to spare block 30, then continue the populated fork at position 3 and
    // prove the model-level continuation matches the baseline.
    let cow = context
        .gpu_paged_kv_cow_prepare_write(
            1,
            &[3],
            &[GpuPagedKvCowDestination::new(20, 2103, 1)],
            7,
            &stream,
        )
        .expect("cow populated fork");
    assert!(cow.changed);
    assert_eq!(cow.sequence.generation, 8);
    assert_eq!(cow.sequence.block_ids, vec![10, 30]);
    assert_eq!(cow.sequence.committed_tokens, 3);
    let mut continuation = BatchBuilder::new(vocab);
    continuation
        .push_on_sequences(4, 3, &[1], true)
        .expect("push continuation token");
    context
        .decode(&continuation.build().expect("continuation batch"))
        .expect("continue populated fork");
    let got_next = context
        .logits(0)
        .expect("fork next logits")
        .values()
        .to_vec();
    context.synchronize();
    let next_diff = got_next
        .iter()
        .zip(expected_next.iter())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0f32, f32::max);
    assert!(
        next_diff <= 2e-3,
        "populated fork continuation diff {next_diff}"
    );
    let source_final = context.gpu_paged_kv_sequence(0).expect("source final");
    assert_eq!(source_final.block_ids, vec![10, 20]);
    assert_eq!(source_final.generation, 1);
    context.gpu_paged_kv_unbind_sequence(0, 1).unwrap();
    context.gpu_paged_kv_unbind_sequence(1, 8).unwrap();
    for resource_id in [2101u64, 2102, 2103] {
        let (_, completion) = context
            .gpu_paged_kv_release_block_with_completion(resource_id, 1)
            .unwrap();
        assert!(
            completion
                .wait_timeout(Duration::from_secs(2))
                .unwrap()
                .destroyed
        );
    }
    drop(context);
    for (mut k, mut v) in owners {
        assert_eq!(k.info().unwrap().view_count, 0);
        assert_eq!(v.info().unwrap().view_count, 0);
        k.release().unwrap();
        v.release().unwrap();
    }
    stream.release().unwrap();
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().unwrap();
}

#[test]
#[ignore = "requires CUDA native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_model_paged_kv_mutation_integrity_guards() {
    assert_eq!(PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION, 1);
    set_log_quiet(true);
    let (runtime, device) = mapped_cuda();
    let gpu_info = forge_core::enumerate_devices()
        .into_iter()
        .find(|info| {
            matches!(
                info.device_type,
                forge_core::DeviceType::Gpu | forge_core::DeviceType::Igpu
            )
        })
        .expect("gpu info");
    let mut model_opts = ModelOptions::default().without_cpu_weight_repacking();
    model_opts.load_mode = ModelLoadMode::MmapNoPrefetch;
    model_opts.gpu_layers = forge_core::GpuLayers::All;
    model_opts.split_mode = SplitMode::None;
    model_opts.devices = Some(vec![gpu_info]);
    let path = support::fixture_path("FORGE_TEST_MODEL", support::TINY_LLAMA);
    let model = Model::load_with_options(&path, &model_opts).expect("load model");
    let vocab = model.vocab_size().unwrap();
    let mut opts = ContextOptions::default();
    opts.n_ctx = 64;
    opts.n_batch = 16;
    opts.n_ubatch = 16;
    opts.n_seq_max = 4;
    opts.n_threads = 1;
    opts.n_threads_batch = 1;
    opts.flash_attn = FlashAttnType::Disabled;
    opts.type_k = DType::F16;
    opts.type_v = DType::F16;
    opts.paged_kv = true;
    let layout = GpuPagedKvLayout {
        n_layer: model.n_layer().unwrap(),
        n_head: model.n_head().unwrap(),
        n_head_kv: model.n_head_kv().unwrap(),
        head_dim_k: model.n_embd().unwrap() / model.n_head().unwrap(),
        head_dim_v: model.n_embd().unwrap() / model.n_head().unwrap(),
        block_tokens: 2,
        dtype_k: DType::F16,
        dtype_v: DType::F16,
    };
    let derived = layout.validate().unwrap();
    let mut context = Context::open(&model, &opts).expect("open context");
    context.gpu_paged_kv_open(&runtime, device, layout).unwrap();
    let mut owners = Vec::new();
    for (block_id, resource_id) in [(10u64, 3101u64), (20, 3102)] {
        let owner_k = runtime
            .allocate_device(device, derived.block_bytes_k)
            .unwrap();
        let owner_v = runtime
            .allocate_device(device, derived.block_bytes_v)
            .unwrap();
        let view_k = owner_k
            .device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)
            .unwrap();
        let view_v = owner_v
            .device_view(0, derived.block_bytes_v, GpuMemoryAccess::ReadWrite)
            .unwrap();
        context
            .gpu_paged_kv_register_block(
                view_k,
                view_v,
                GpuPagedKvBlockDescriptor::new(resource_id, 1, block_id, 1, false),
            )
            .unwrap();
        owners.push((owner_k, owner_v));
    }
    context
        .gpu_paged_kv_bind_sequence(0, 1, 0, &[10, 20], 0)
        .expect("bind sequence 0");
    let mut batch = BatchBuilder::new(vocab);
    for (position, token) in [1u32, 2].into_iter().enumerate() {
        batch
            .push_on_sequences(token, position as u32, &[0], position == 1)
            .expect("push paged token");
    }
    context
        .decode(&batch.build().expect("paged batch"))
        .expect("paged decode");
    context.synchronize();
    let after_decode = context.gpu_paged_kv_sequence(0).unwrap();
    assert_eq!(after_decode.committed_tokens, 2);
    let integrity = context.gpu_paged_kv_mirror_integrity().unwrap();
    assert!(integrity.is_coherent());
    assert_eq!(
        integrity.contract_version,
        PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION
    );
    assert_eq!(integrity.mirrored_committed_tokens, 0);
    assert_eq!(integrity.native_committed_tokens, 2);
    assert_eq!(integrity.committed_lag_sequences, 1);

    // Explicit mirror synchronization reconciles decode progress only after
    // native/mirror coherence validation.
    let synced = context.gpu_paged_kv_sync_mirror().unwrap();
    assert!(synced.is_coherent());
    assert_eq!(synced.mirrored_committed_tokens, 2);
    assert_eq!(synced.committed_lag_sequences, 0);

    let observation = context.memory_mutation_integrity();
    assert_eq!(
        observation.contract_version,
        PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION
    );
    assert_eq!(
        observation.policy,
        MemoryMutationPolicy::ProviderOwnedPagedKv
    );
    assert!(!observation.direct_mutations_allowed);
    assert!(observation.provider_owned_mutations_required);
    assert!(observation.paged_kv_session_active);
    assert_eq!(observation.rejected_generic_mutation_attempts, 0);

    {
        let mut memory = context.memory().expect("native memory remains observable");
        assert_eq!(
            memory.mutation_policy(),
            MemoryMutationPolicy::ProviderOwnedPagedKv
        );
        assert_eq!(memory.pos_min(0).unwrap(), Some(0));
        assert_eq!(memory.pos_max(0).unwrap(), Some(1));
        for error in [
            memory
                .remove_range(0, 0, None)
                .expect_err("remove_range blocked"),
            memory.copy_seq(0, 1).expect_err("copy_seq blocked"),
            memory.keep_seq(0).expect_err("keep_seq blocked"),
            memory
                .shift_positions(0, 0, None, 1)
                .expect_err("shift blocked"),
            memory
                .scale_positions(0, 0, None, 2)
                .expect_err("scale blocked"),
            memory.try_clear(true).expect_err("try_clear blocked"),
        ] {
            assert!(error.to_string().contains("blocked"), "{error}");
            assert!(error.to_string().starts_with("memory error: "), "{error}");
        }
        // Legacy clear() cannot report an error: it must perform no native
        // mutation and record the rejected attempt.
        memory.clear(true);
        let after_attempts = memory.mutation_integrity();
        assert_eq!(after_attempts.rejected_generic_mutation_attempts, 7);
    }
    let after_memory_attempts = context.memory_mutation_integrity();
    assert_eq!(after_memory_attempts.rejected_generic_mutation_attempts, 7);

    // Refused mutations left native/mirror state untouched and coherent.
    let after_guards = context.gpu_paged_kv_sequence(0).unwrap();
    assert_eq!(after_guards.generation, after_decode.generation);
    assert_eq!(after_guards.block_ids, after_decode.block_ids);
    assert_eq!(after_guards.committed_tokens, 2);
    assert!(context
        .gpu_paged_kv_mirror_integrity()
        .unwrap()
        .is_coherent());

    // Generic state serialization/import and the legacy host paged-KV bridge
    // are fail-closed while the model-level GPU session owns the tables.
    assert!(context.state_size().is_err());
    assert!(context.export_state().is_err());
    assert!(context.import_state(&State::from_bytes(vec![])).is_err());
    assert!(context.seq_state_size(0).is_err());
    assert!(context.export_seq_state(0).is_err());
    assert!(context
        .import_seq_state(0, &SeqState::from_bytes(vec![]))
        .is_err());
    let paged_layout = PagedKvLayout::new(
        PagedKvFormat::F16,
        layout.n_layer,
        layout.n_head_kv,
        layout.head_dim_k,
        layout.head_dim_v,
        layout.block_tokens,
    )
    .unwrap();
    assert!(context.paged_kv_configure(&paged_layout).is_err());
    assert!(context.paged_kv_register_blocks(Vec::new()).is_err());
    assert!(context
        .paged_kv_unregister_block(PagedKvBlockId::new(10), 1)
        .is_err());
    assert!(context
        .paged_kv_set_sequence(0, 2, 1, &[PagedKvBlockId::new(10)], 0)
        .is_err());
    assert!(context.paged_kv_remove_sequence(0, 1).is_err());
    assert!(context.observe_paged_kv(0).is_err());
    assert_eq!(context.gpu_paged_kv_sequence(0).unwrap().generation, 1);
    assert!(context
        .gpu_paged_kv_mirror_integrity()
        .unwrap()
        .is_coherent());

    // Provider-owned decode remains usable after rejected legacy attempts.
    let mut next = BatchBuilder::new(vocab);
    next.push_on_sequences(3, 2, &[0], true).unwrap();
    context
        .decode(&next.build().expect("next paged batch"))
        .expect("provider decode remains usable");
    context.synchronize();
    assert_eq!(
        context.gpu_paged_kv_sequence(0).unwrap().committed_tokens,
        3
    );

    context.gpu_paged_kv_unbind_sequence(0, 1).unwrap();
    for resource_id in [3101u64, 3102] {
        let (_, completion) = context
            .gpu_paged_kv_release_block_with_completion(resource_id, 1)
            .unwrap();
        assert!(
            completion
                .wait_timeout(Duration::from_secs(2))
                .unwrap()
                .destroyed
        );
    }
    drop(context);
    for (mut k, mut v) in owners {
        assert_eq!(k.info().unwrap().view_count, 0);
        assert_eq!(v.info().unwrap().view_count, 0);
        k.release().unwrap();
        v.release().unwrap();
    }
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().unwrap();
}

#[test]
#[ignore = "requires CUDA native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_model_paged_kv_fork_copy_cow() {
    set_log_quiet(true);
    let (runtime, device) = mapped_cuda();
    let gpu_info = forge_core::enumerate_devices()
        .into_iter()
        .find(|info| {
            matches!(
                info.device_type,
                forge_core::DeviceType::Gpu | forge_core::DeviceType::Igpu
            )
        })
        .expect("gpu info");
    let mut model_opts = ModelOptions::default().without_cpu_weight_repacking();
    model_opts.load_mode = ModelLoadMode::MmapNoPrefetch;
    model_opts.gpu_layers = forge_core::GpuLayers::All;
    model_opts.split_mode = SplitMode::None;
    model_opts.devices = Some(vec![gpu_info]);
    let path = support::fixture_path("FORGE_TEST_MODEL", support::TINY_LLAMA);
    let model = Model::load_with_options(&path, &model_opts).expect("load model");
    let mut opts = ContextOptions::default();
    opts.n_ctx = 64;
    opts.n_batch = 16;
    opts.n_ubatch = 16;
    opts.n_seq_max = 4;
    opts.n_threads = 1;
    opts.n_threads_batch = 1;
    opts.flash_attn = FlashAttnType::Disabled;
    opts.type_k = DType::F16;
    opts.type_v = DType::F16;
    opts.paged_kv = true;
    let mut context = Context::open(&model, &opts).expect("open context");
    let layout = GpuPagedKvLayout {
        n_layer: 1,
        n_head: model.n_head().unwrap(),
        n_head_kv: model.n_head_kv().unwrap(),
        head_dim_k: model.n_embd().unwrap() / model.n_head().unwrap(),
        head_dim_v: model.n_embd().unwrap() / model.n_head().unwrap(),
        block_tokens: 2,
        dtype_k: DType::F16,
        dtype_v: DType::F16,
    };
    let derived = layout.validate().unwrap();
    context.gpu_paged_kv_open(&runtime, device, layout).unwrap();
    let mut owners = Vec::new();
    for (block_id, resource_id) in [(10u64, 2001u64), (20, 2002), (30, 2003)] {
        let owner_k = runtime
            .allocate_device(device, derived.block_bytes_k)
            .unwrap();
        let owner_v = runtime
            .allocate_device(device, derived.block_bytes_v)
            .unwrap();
        let view_k = owner_k
            .device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)
            .unwrap();
        let view_v = owner_v
            .device_view(0, derived.block_bytes_v, GpuMemoryAccess::ReadWrite)
            .unwrap();
        context
            .gpu_paged_kv_register_block(
                view_k,
                view_v,
                GpuPagedKvBlockDescriptor::new(resource_id, 1, block_id, 1, false),
            )
            .unwrap();
        owners.push((owner_k, owner_v));
    }
    let stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .unwrap();
    // Bind sequence 0 using blocks 10,20; fork sequence 1; shared observation.
    context
        .gpu_paged_kv_bind_sequence(0, 1, 0, &[10, 20], 0)
        .unwrap();
    let fork = context
        .gpu_paged_kv_fork_sequence(0, 1, 1, 0)
        .expect("model fork");
    assert_eq!(fork.block_ids, vec![10, 20]);
    let shared = context.gpu_paged_kv_shared_blocks().unwrap();
    assert_eq!(shared.len(), 2);
    // Model copy D2D between spare block 10? block 10 is mapped; use source 10
    // and destination 30 (unmapped).
    let mut copy = context
        .gpu_paged_kv_copy_block(2001, 1, 2003, 1, &stream)
        .expect("model copy");
    assert_eq!(
        copy.wait_timeout(Duration::from_secs(5)).unwrap(),
        GpuPagedKvCopyState::Completed
    );
    // COW sequence 1 block 10 -> spare block 30.
    let cow = context
        .gpu_paged_kv_cow_prepare_write(
            1,
            &[0],
            &[GpuPagedKvCowDestination::new(10, 2003, 1)],
            1,
            &stream,
        )
        .expect("model cow");
    assert!(cow.changed);
    assert_eq!(cow.sequence.block_ids, vec![30, 20]);
    assert_eq!(cow.sequence.generation, 2);
    let native_seq = context.gpu_paged_kv_sequence(1).unwrap();
    assert_eq!(native_seq.block_ids, vec![30, 20]);
    assert_eq!(
        context.gpu_paged_kv_sequence(0).unwrap().block_ids,
        vec![10, 20]
    );
    context.gpu_paged_kv_unbind_sequence(0, 1).unwrap();
    context.gpu_paged_kv_unbind_sequence(1, 2).unwrap();
    for resource_id in [2001u64, 2002, 2003] {
        let (_, completion) = context
            .gpu_paged_kv_release_block_with_completion(resource_id, 1)
            .unwrap();
        assert!(
            completion
                .wait_timeout(Duration::from_secs(2))
                .unwrap()
                .destroyed
        );
    }
    drop(context);
    for (mut k, mut v) in owners {
        assert_eq!(k.info().unwrap().view_count, 0);
        assert_eq!(v.info().unwrap().view_count, 0);
        k.release().unwrap();
        v.release().unwrap();
    }
    let mut stream = stream;
    stream.release().unwrap();
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().unwrap();
}

#[test]
#[ignore = "requires CUDA native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_paged_kv_byte_transaction_restores_destinations() {
    assert_eq!(CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION, 1);
    let (runtime, device) = mapped_cuda();
    let layout = GpuPagedKvLayout {
        n_layer: 1,
        n_head: 2,
        n_head_kv: 1,
        head_dim_k: 8,
        head_dim_v: 8,
        block_tokens: 2,
        dtype_k: DType::F32,
        dtype_v: DType::F32,
    };
    let derived = layout.validate().unwrap();
    let mut gpu = GpuPagedKv::open(&runtime, device, layout).expect("open paged");
    let scratch_initial = gpu.scratch_pool_observation();
    assert_eq!(
        scratch_initial.contract_version,
        CUDA_PAGED_KV_SCRATCH_POOL_CONTRACT_VERSION
    );
    assert_eq!(scratch_initial.active_leases, 0);
    assert_eq!(scratch_initial.cached_buffers, 0);
    assert_eq!(scratch_initial.allocation_requests, 0);
    let mut stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("transfer stream");
    let mut owners = Vec::new();
    for (block_id, resource_id) in [
        (10u64, 4001u64),
        (20u64, 4002u64),
        (30u64, 4003u64),
        (40u64, 4004u64),
    ] {
        let owner_k = runtime
            .allocate_device(device, derived.block_bytes_k)
            .unwrap();
        let owner_v = runtime
            .allocate_device(device, derived.block_bytes_v)
            .unwrap();
        owners.push((owner_k, owner_v, block_id, resource_id));
    }
    let sentinel_k: Vec<u8> = (0..derived.block_bytes_k)
        .map(|index| ((index * 37 + 11) % 251) as u8)
        .collect();
    let sentinel_v: Vec<u8> = (0..derived.block_bytes_v)
        .map(|index| ((index * 53 + 7) % 241) as u8)
        .collect();
    for (owner_k, owner_v, _, _) in owners.iter().skip(2) {
        upload(&runtime, &stream, owner_k, &sentinel_k);
        upload(&runtime, &stream, owner_v, &sentinel_v);
    }
    let mut registered_owners = Vec::new();
    for (index, (owner_k, owner_v, block_id, resource_id)) in owners.iter().enumerate() {
        let view_k = owner_k
            .device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)
            .unwrap();
        // Destination block 40 has a read-only V view so V submission fails
        // after K was submitted/completed, exercising byte rollback.
        let v_access = if index == 3 {
            GpuMemoryAccess::ReadOnly
        } else {
            GpuMemoryAccess::ReadWrite
        };
        let view_v = owner_v
            .device_view(0, derived.block_bytes_v, v_access)
            .unwrap();
        gpu.register_block(
            view_k,
            view_v,
            GpuPagedKvBlockDescriptor::new(*resource_id, 1, *block_id, 1, false),
        )
        .unwrap();
        registered_owners.push((*resource_id, 1u64));
    }
    let backend = gpu.session().backend().clone();
    gpu.bind_sequence(0, 1, 0, &[10, 20], 4).unwrap();
    let positions = [0i32, 1, 2, 3];
    let k_values: Vec<f32> = (0..4u32)
        .flat_map(|t| (0..8u32).map(move |d| f32_value(0, t, 0, d, 0)))
        .collect();
    let v_values: Vec<f32> = (0..4u32)
        .flat_map(|t| (0..8u32).map(move |d| f32_value(0, t, 0, d, 7)))
        .collect();
    let k_tensor = Tensor::from_f32(&backend, &[8, 1, 4], &k_values).unwrap();
    let v_tensor = Tensor::from_f32(&backend, &[8, 1, 4], &v_values).unwrap();
    gpu.store_layer(0, 0, &positions, &k_tensor, &v_tensor)
        .unwrap();
    gpu.synchronize().unwrap();
    let fork = gpu.fork_sequence(0, 1, 1, 0).expect("populated fork");
    assert_eq!(fork.block_ids, vec![10, 20]);
    let source_k_before = download(
        &runtime,
        &stream,
        &owners[0].0,
        derived.block_bytes_k as usize,
    );
    let source_v_before = download(
        &runtime,
        &stream,
        &owners[0].1,
        derived.block_bytes_v as usize,
    );

    // Multi-copy COW: copy 10->30 succeeds, copy 20->40 fails on V because the
    // destination V view is read-only. Both destinations must be restored to
    // their exact sentinel bytes and metadata/refcounts left unchanged.
    let destinations = [
        GpuPagedKvCowDestination::new(10, 4003, 1),
        GpuPagedKvCowDestination::new(20, 4004, 1),
    ];
    let cow_error = gpu
        .cow_prepare_write(1, &[0, 2], &destinations, 1, &stream)
        .expect_err("V read-only destination must fail the COW transaction");
    assert!(
        matches!(cow_error, GpuError::InvalidArgument(_)),
        "{cow_error:?}"
    );
    let scratch_after_cow = gpu.scratch_pool_observation();
    assert_eq!(scratch_after_cow.active_leases, 0);
    assert_eq!(scratch_after_cow.cached_buffers, 4);
    assert_eq!(
        scratch_after_cow.cached_bytes,
        2 * (derived.block_bytes_k + derived.block_bytes_v)
    );
    assert_eq!(scratch_after_cow.allocation_requests, 4);
    assert_eq!(scratch_after_cow.reuse_count, 0);
    assert_eq!(
        gpu.safety_observation().health,
        GpuScopeHealth::Healthy,
        "proven byte restoration must not quarantine the session"
    );
    let seq1 = gpu.sequence(1).expect("sequence 1");
    assert_eq!(seq1.block_ids, vec![10, 20]);
    assert_eq!(seq1.generation, 1);
    assert_eq!(gpu.sequence(0).unwrap().block_ids, vec![10, 20]);
    assert!(gpu
        .shared_blocks()
        .expect("shared blocks")
        .iter()
        .all(|block| block.sequence_refs == 2));
    assert_eq!(gpu.block_observation(4003, 1).unwrap().sequence_refs, 0);
    assert_eq!(gpu.block_observation(4004, 1).unwrap().sequence_refs, 0);
    for index in 2..4 {
        assert_eq!(
            download(
                &runtime,
                &stream,
                &owners[index].0,
                derived.block_bytes_k as usize
            ),
            sentinel_k,
            "destination K bytes must be restored for block index {index}"
        );
        assert_eq!(
            download(
                &runtime,
                &stream,
                &owners[index].1,
                derived.block_bytes_v as usize
            ),
            sentinel_v,
            "destination V bytes must be restored for block index {index}"
        );
    }
    assert_eq!(
        download(
            &runtime,
            &stream,
            &owners[0].0,
            derived.block_bytes_k as usize
        ),
        source_k_before
    );
    assert_eq!(
        download(
            &runtime,
            &stream,
            &owners[0].1,
            derived.block_bytes_v as usize
        ),
        source_v_before
    );

    // Direct copy: K submission succeeds and V submission fails on the
    // read-only V view; K must be restored from its pre-image.
    let copy_error = gpu
        .copy_block(4001, 1, 4004, 1, &stream)
        .expect_err("direct copy with read-only V destination must fail");
    assert!(
        matches!(copy_error, GpuError::InvalidArgument(_)),
        "{copy_error:?}"
    );
    let scratch_after_copy = gpu.scratch_pool_observation();
    assert_eq!(scratch_after_copy.active_leases, 0);
    assert_eq!(scratch_after_copy.cached_buffers, 4);
    assert_eq!(scratch_after_copy.allocation_requests, 4);
    assert_eq!(scratch_after_copy.reuse_count, 2);
    assert_eq!(
        gpu.safety_observation().health,
        GpuScopeHealth::Healthy,
        "direct-copy byte restoration must not quarantine the session"
    );
    assert_eq!(
        gpu.sequence(0).unwrap().block_ids,
        vec![10, 20],
        "failed direct copy must not alter sequence metadata"
    );
    assert_eq!(
        download(
            &runtime,
            &stream,
            &owners[3].0,
            derived.block_bytes_k as usize
        ),
        sentinel_k,
        "direct-copy K destination must be restored"
    );
    assert_eq!(
        download(
            &runtime,
            &stream,
            &owners[3].1,
            derived.block_bytes_v as usize
        ),
        sentinel_v,
        "direct-copy V destination must remain untouched"
    );

    gpu.set_scratch_cache_limit(0, 0)
        .expect("disable scratch cache");
    let scratch_trimmed = gpu.scratch_pool_observation();
    assert_eq!(scratch_trimmed.max_cached_bytes, 0);
    assert_eq!(scratch_trimmed.max_cached_buffers, 0);
    assert_eq!(scratch_trimmed.cached_buffers, 0);
    assert_eq!(scratch_trimmed.cached_bytes, 0);
    assert_eq!(scratch_trimmed.discard_count, 4);
    gpu.unbind_sequence(0, 1).unwrap();
    gpu.unbind_sequence(1, 1).unwrap();
    for (resource_id, generation) in registered_owners {
        let (_, completion) = gpu
            .release_block_with_completion(resource_id, generation)
            .unwrap();
        assert!(
            completion
                .wait_timeout(Duration::from_secs(2))
                .unwrap()
                .destroyed
        );
    }
    drop(gpu);
    for (mut owner_k, mut owner_v, _, _) in owners {
        assert_eq!(owner_k.info().unwrap().view_count, 0);
        assert_eq!(owner_v.info().unwrap().view_count, 0);
        owner_k.release().unwrap();
        owner_v.release().unwrap();
    }
    stream.release().unwrap();
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().unwrap();
}

#[test]
#[ignore = "requires CUDA native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_paged_kv_owner_thread_retirement_retains_preimages_and_leases() {
    let (runtime, device) = mapped_cuda();
    let layout = GpuPagedKvLayout {
        n_layer: 1,
        n_head: 64,
        n_head_kv: 64,
        head_dim_k: 256,
        head_dim_v: 256,
        block_tokens: 2048,
        dtype_k: DType::F32,
        dtype_v: DType::F32,
    };
    let derived = layout.validate().unwrap();
    let mut gpu = GpuPagedKv::open(&runtime, device, layout).expect("open paged");
    let stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("stream");
    let mut owners = Vec::new();
    for (block_id, resource_id) in [(70u64, 3001u64), (71u64, 3002u64)] {
        let owner_k = runtime
            .allocate_device(device, derived.block_bytes_k)
            .unwrap();
        let owner_v = runtime
            .allocate_device(device, derived.block_bytes_v)
            .unwrap();
        let view_k = owner_k
            .device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)
            .unwrap();
        let view_v = owner_v
            .device_view(0, derived.block_bytes_v, GpuMemoryAccess::ReadWrite)
            .unwrap();
        gpu.register_block(
            view_k,
            view_v,
            GpuPagedKvBlockDescriptor::new(resource_id, 1, block_id, 1, false),
        )
        .expect("register block");
        owners.push((owner_k, owner_v));
    }

    // The 128 MiB K + 128 MiB V commit copy is still pending immediately after
    // submission, so retirement must retain the native operation and its
    // pre-images instead of waiting or dropping them.
    let copy = gpu
        .copy_block(3001, 1, 3002, 1, &stream)
        .expect("submit large D2D copy");
    assert_eq!(copy.state(), GpuPagedKvCopyState::Pending);
    let scratch_pending = gpu.scratch_pool_observation();
    assert_eq!(scratch_pending.active_leases, 2);
    assert_eq!(
        scratch_pending.active_capacity_bytes,
        derived.block_bytes_k + derived.block_bytes_v
    );
    assert_eq!(scratch_pending.cached_buffers, 0);

    let mut retirement = GpuOwnerRetirementQueue::new();
    assert_eq!(
        retirement
            .retire_paged_kv_copy(copy)
            .expect("retire pending paged copy"),
        GpuOwnerRetirementOutcome::PendingOwnerThreadDrain
    );
    assert_eq!(retirement.observation().unwrap().pending, 1);
    let session_retirement: GpuSessionRetirementObservation = gpu
        .retirement_observation()
        .expect("paged session retirement observation");
    assert_eq!(
        session_retirement.contract_version,
        GPU_SESSION_RETIREMENT_CONTRACT_VERSION
    );
    assert_eq!(session_retirement.pending, 1);
    assert!(!session_retirement.is_clear());
    assert!(!gpu.safety_observation().can_shutdown);

    // Release both endpoint resources while the retired copy is pending. The
    // operation/read/write leases must defer destruction and keep pre-images.
    let (src_release, src_completion) = gpu
        .release_block_with_completion(3001, 1)
        .expect("release source block");
    let (dst_release, dst_completion) = gpu
        .release_block_with_completion(3002, 1)
        .expect("release destination block");
    assert!(src_release.deferred);
    assert!(dst_release.deferred);
    assert!(!src_completion.is_destroyed());
    assert!(!dst_completion.is_destroyed());
    assert_eq!(gpu.scratch_pool_observation().active_leases, 2);
    assert_eq!(gpu.scratch_pool_observation().cached_buffers, 0);
    assert_eq!(retirement.drain().unwrap().pending, 1);
    for _ in 0..3 {
        assert!(matches!(gpu.try_shutdown(), Err(GpuError::Busy(_))));
        assert_eq!(gpu.retirement_observation().unwrap().pending, 1);
        assert!(!src_completion.is_destroyed());
        assert!(!dst_completion.is_destroyed());
    }
    assert!(matches!(retirement.try_shutdown(), Err(GpuError::Busy(_))));

    // Completing the stream does not itself retire the handle: the queue still
    // owns the operation, leases, fence and pre-image scratch until drained.
    stream.synchronize().expect("synchronize copy stream");
    assert!(!src_completion.is_destroyed());
    assert!(!dst_completion.is_destroyed());
    assert_eq!(gpu.scratch_pool_observation().active_leases, 2);
    assert_eq!(gpu.scratch_pool_observation().cached_buffers, 0);
    assert!(matches!(gpu.try_shutdown(), Err(GpuError::Busy(_))));

    // Owner-thread drain releases pre-images/leases and clears the session
    // retirement gate; only then may paged session shutdown succeed.
    let drained = retirement.drain().expect("drain completed retired copy");
    assert_eq!(drained.pending, 0);
    assert_eq!(drained.completed_and_released, 1);
    assert_eq!(drained.failed_rolled_back_and_released, 0);
    assert_eq!(drained.failed_retained, 0);
    assert!(src_completion.is_destroyed());
    assert!(dst_completion.is_destroyed());
    let session_retirement = gpu.retirement_observation().unwrap();
    assert_eq!(session_retirement.pending, 0);
    assert_eq!(session_retirement.completed_and_released, 1);
    assert!(session_retirement.is_clear());
    let shutdown_state = gpu.try_shutdown().expect("shutdown paged session");
    assert_eq!(shutdown_state.registry.live_resources, 0);
    assert_eq!(shutdown_state.registry.destroyed_resources, 2);
    assert_eq!(shutdown_state.registry.inflight_operations, 0);
    assert!(shutdown_state.registry.shutdown);
    assert_eq!(
        retirement
            .try_shutdown()
            .expect("shutdown retired copy queue")
            .total_retired,
        1
    );

    for (mut k, mut v) in owners {
        assert_eq!(k.info().unwrap().view_count, 0);
        assert_eq!(v.info().unwrap().view_count, 0);
        k.release().expect("release source/dest K owner");
        v.release().expect("release source/dest V owner");
    }
    let mut stream = stream;
    stream.release().expect("release stream");
    let stats = runtime.stats().expect("runtime stats");
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().expect("runtime shutdown");
}

#[test]
#[ignore = "requires CUDA native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_context_paged_copy_retirement_context_teardown_then_drain() {
    let (runtime, device) = mapped_cuda();
    let stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("stream");
    // 64 MiB K + 64 MiB V commit copy; large enough to remain pending at
    // retirement so Context teardown runs while the operation is unresolved.
    let (mut context, owners) = open_model_paged_context_with_blocks(
        &runtime,
        device,
        4_194_304,
        &[(70, 3001), (71, 3002)],
    );
    let copy = context
        .gpu_paged_kv_copy_block(3001, 1, 3002, 1, &stream)
        .expect("context-created paged copy");
    assert_eq!(copy.state(), GpuPagedKvCopyState::Pending);
    let mut retirement = GpuOwnerRetirementQueue::new();
    assert_eq!(
        retirement
            .retire_paged_kv_copy(copy)
            .expect("retire context copy"),
        GpuOwnerRetirementOutcome::PendingOwnerThreadDrain
    );
    assert_eq!(retirement.observation().unwrap().pending, 1);

    // Drop the owning Context while the retired copy is still pending. Context
    // has no shutdown result; its teardown must not destroy backing views,
    // scratch pre-images, leases or fences retained by the operation/queue.
    drop(context);
    assert_eq!(retirement.observation().unwrap().pending, 1);
    assert_eq!(owners[0].0.info().unwrap().view_count, 1);
    assert_eq!(owners[0].1.info().unwrap().view_count, 1);
    assert_eq!(owners[1].0.info().unwrap().view_count, 1);
    assert_eq!(owners[1].1.info().unwrap().view_count, 1);

    // Owner-thread completion/drain releases all operation retentions and the
    // views kept alive past Context teardown.
    stream.synchronize().expect("synchronize transfer stream");
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    let drained = loop {
        let observation = retirement.drain().expect("drain retired context copy");
        if observation.pending == 0 {
            break observation;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "context-created retired copy did not complete after stream sync"
        );
        std::thread::sleep(Duration::from_millis(1));
    };
    assert_eq!(drained.completed_and_released, 1);
    assert_eq!(drained.failed_retained, 0);
    for (k, v) in &owners {
        assert_eq!(k.info().unwrap().view_count, 0);
        assert_eq!(v.info().unwrap().view_count, 0);
    }
    assert_eq!(
        retirement
            .try_shutdown()
            .expect("shutdown retired context copy queue")
            .total_retired,
        1
    );

    for (mut k, mut v) in owners {
        k.release().expect("release source/dest K owner");
        v.release().expect("release source/dest V owner");
    }
    let mut stream = stream;
    stream.release().expect("release stream");
    let stats = runtime.stats().expect("runtime stats");
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().expect("runtime shutdown");
}

#[test]
#[ignore = "requires CUDA native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_context_paged_copy_retirement_queue_drop_before_context() {
    let (runtime, device) = mapped_cuda();
    let stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("stream");
    let (mut context, owners) = open_model_paged_context_with_blocks(
        &runtime,
        device,
        4_194_304,
        &[(72, 4001), (73, 4002)],
    );
    let copy = context
        .gpu_paged_kv_copy_block(4001, 1, 4002, 1, &stream)
        .expect("context-created paged copy");
    assert_eq!(copy.state(), GpuPagedKvCopyState::Pending);
    let mut retirement = GpuOwnerRetirementQueue::new();
    assert_eq!(
        retirement
            .retire_paged_kv_copy(copy)
            .expect("retire context copy"),
        GpuOwnerRetirementOutcome::PendingOwnerThreadDrain
    );
    assert_eq!(retirement.observation().unwrap().pending, 1);

    // Queue destruction on the owner thread performs the safe blocking/fail-
    // closed operation disposition before Context teardown. The live Context
    // still owns its registered views until it is dropped.
    drop(retirement);
    for (k, v) in &owners {
        assert_eq!(k.info().unwrap().view_count, 1);
        assert_eq!(v.info().unwrap().view_count, 1);
    }
    drop(context);
    for (k, v) in &owners {
        assert_eq!(k.info().unwrap().view_count, 0);
        assert_eq!(v.info().unwrap().view_count, 0);
    }

    for (mut k, mut v) in owners {
        k.release().expect("release source/dest K owner");
        v.release().expect("release source/dest V owner");
    }
    let mut stream = stream;
    stream.release().expect("release stream");
    let stats = runtime.stats().expect("runtime stats");
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().expect("runtime shutdown");
}

#[test]
#[ignore = "requires CUDA native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_context_paged_copy_retirement_drain_before_context_teardown() {
    let (runtime, device) = mapped_cuda();
    let stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("stream");
    let (mut context, owners) = open_model_paged_context_with_blocks(
        &runtime,
        device,
        4_194_304,
        &[(74, 5001), (75, 5002)],
    );
    let copy = context
        .gpu_paged_kv_copy_block(5001, 1, 5002, 1, &stream)
        .expect("context-created paged copy");
    assert_eq!(copy.state(), GpuPagedKvCopyState::Pending);
    let mut retirement = GpuOwnerRetirementQueue::new();
    assert_eq!(
        retirement
            .retire_paged_kv_copy(copy)
            .expect("retire context copy"),
        GpuOwnerRetirementOutcome::PendingOwnerThreadDrain
    );
    assert_eq!(retirement.observation().unwrap().pending, 1);

    // Drain the retired operation on the owner thread before Context teardown.
    stream.synchronize().expect("synchronize transfer stream");
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    let drained = loop {
        let observation = retirement.drain().expect("drain retired context copy");
        if observation.pending == 0 {
            break observation;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "retired context copy did not drain"
        );
        std::thread::sleep(Duration::from_millis(1));
    };
    assert_eq!(drained.completed_and_released, 1);
    assert_eq!(drained.failed_retained, 0);
    assert!(retirement.try_shutdown().is_ok());
    // The live Context still owns its registered views even though the
    // operation's retentions have been released.
    for (k, v) in &owners {
        assert_eq!(k.info().unwrap().view_count, 1);
        assert_eq!(v.info().unwrap().view_count, 1);
    }
    drop(context);
    for (k, v) in &owners {
        assert_eq!(k.info().unwrap().view_count, 0);
        assert_eq!(v.info().unwrap().view_count, 0);
    }

    for (mut k, mut v) in owners {
        k.release().expect("release source/dest K owner");
        v.release().expect("release source/dest V owner");
    }
    let mut stream = stream;
    stream.release().expect("release stream");
    let stats = runtime.stats().expect("runtime stats");
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().expect("runtime shutdown");
}
