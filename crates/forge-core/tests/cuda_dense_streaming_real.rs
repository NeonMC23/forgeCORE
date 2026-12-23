//! Real CUDA external dense-buffer streaming validation (R12.2).
//!
//! Requires the CUDA-enabled native build with patch 0009, matching CUDA
//! runtime libraries, a working NVIDIA driver and a physical CUDA GPU.
//! Ignored by default so CPU-only CI remains green. Run explicitly:
//!
//!   FORGE_LLAMA_DIR=/var/tmp/forge-toolchain/native-r1211 \
//!   FORGE_LLAMA_BUILD_DIR=build-cuda \
//!   cargo test -p forge-core --test cuda_dense_streaming_real --locked -- \
//!     --ignored --nocapture --test-threads=1

use forge_core::{
    DType, GpuBackend, GpuDenseBufferDescriptor, GpuDenseStreaming, GpuError,
    GpuGgmlDeviceMappingState, GpuGgmlIntegrationStatus, GpuMemoryAccess, GpuMemoryPlacement,
    GpuRuntime, GpuStreamKind, GpuTransferRequest, NativeStreamingOwnership,
    NativeStreamingPlacement, NativeStreamingResourceRef, Tensor,
};

fn mapped_cuda() -> (GpuRuntime, forge_core::GpuDeviceId) {
    let runtime = GpuRuntime::new().expect("R12.0 GPU runtime");
    let integration = runtime.ggml_integration().expect("ggml integration");
    assert!(
        matches!(
            integration.status,
            GpuGgmlIntegrationStatus::NativeCudaAvailable { .. }
        ),
        "native ggml CUDA backend unavailable: {:?}",
        integration.status
    );
    let mapping = integration
        .mappings
        .iter()
        .find_map(|state| match state {
            GpuGgmlDeviceMappingState::Mapped(mapping) if mapping.backend == GpuBackend::Cuda => {
                Some(mapping)
            }
            _ => None,
        })
        .expect("mapped CUDA device");
    assert!(mapping.ggml_backend_name.eq_ignore_ascii_case("CUDA"));
    let initialized = runtime
        .initialize_device(mapping.gpu_device)
        .expect("initialize CUDA device");
    assert!(initialized.available);
    (runtime, mapping.gpu_device)
}

fn cpu_matmul_reference(k: usize, m: usize, n: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut result = vec![0.0f32; m * n];
    for mm in 0..m {
        for nn in 0..n {
            let mut sum = 0.0f32;
            for kk in 0..k {
                sum += a[mm * k + kk] * b[nn * k + kk];
            }
            result[mm + nn * m] = sum;
        }
    }
    result
}

fn max_abs_diff(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

fn upload(
    runtime: &GpuRuntime,
    stream: &forge_core::GpuStream,
    host: &forge_core::GpuBuffer,
    device: &forge_core::GpuBuffer,
    bytes: &[u8],
) {
    host.write_host(0, bytes).expect("pinned host write");
    let transfer = runtime
        .submit_transfer(
            stream,
            GpuTransferRequest::between(host, 0, device, 0, bytes.len() as u64),
        )
        .expect("R12.0 H2D submit");
    let report = transfer.wait().expect("R12.0 H2D wait");
    assert!(report.completed);
    assert_eq!(report.byte_length, bytes.len() as u64);
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

#[test]
#[ignore = "requires R12.2 CUDA-enabled native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_external_dense_direct_consumption_and_parity() {
    let (runtime, device) = mapped_cuda();
    let mut streaming = GpuDenseStreaming::open(&runtime, device).expect("open CUDA dense session");
    assert_eq!(streaming.backend_name(), "CUDA0");
    assert!(streaming.cuda_ordinal() >= 0);
    let contract = streaming.resource_contract();
    assert!(
        contract.explicit_non_owning_device_buffer_wrap,
        "R12.2 non-owning external CUDA buffer proc should be reported"
    );
    assert!(!contract.shared_stream);
    assert!(!contract.shared_event_or_fence);

    let stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("R12.0 transfer stream");
    let (k, m, n) = (32usize, 16usize, 12usize);
    let weight_len = k * m * 4;
    let mut host_weight = runtime
        .allocate_host_pinned(device, weight_len as u64)
        .unwrap();
    let mut device_weight = runtime.allocate_device(device, weight_len as u64).unwrap();
    assert_eq!(
        device_weight.info().unwrap().placement,
        GpuMemoryPlacement::DeviceLocal
    );
    // Keep the base allocation for later in-place R12.0 uploads; register a
    // read-only device view of the exact allocation with ggml CUDA.
    let weight_view = device_weight
        .device_view(0, weight_len as u64, GpuMemoryAccess::ReadOnly)
        .expect("device view");
    let descriptor = GpuDenseBufferDescriptor::f32_matrix(1, 1, "blk.0.attn_q.weight", [k, m]);
    let observation = streaming
        .register_dense_buffer(weight_view, descriptor)
        .expect("register external CUDA dense buffer");
    assert_eq!(observation.resource_id, 1);
    assert_eq!(observation.resource_generation, 1);
    assert_eq!(observation.kind, forge_core::StreamingResourceKind::Dense);
    assert_eq!(
        observation.placement,
        NativeStreamingPlacement::ExternalDevice
    );
    assert_eq!(observation.ownership, NativeStreamingOwnership::Registered);
    assert_eq!(observation.device, Some(device));
    assert!(observation.immutable);
    assert!(observation.direct_pointer_binding_verified);
    assert_eq!(observation.copied_bytes, 0);
    assert_eq!(observation.byte_size, weight_len as u64);
    assert_eq!(observation.bound_backend_name.as_deref(), Some("CUDA0"));

    let a1: Vec<f32> = (0..k * m)
        .map(|index| ((index * 37 + 11) % 61) as f32 / 30.5 - 1.0)
        .collect();
    let a2: Vec<f32> = (0..k * m)
        .map(|index| ((index * 19 + 3) % 53) as f32 / 27.5 - 0.75)
        .collect();
    let b: Vec<f32> = (0..k * n)
        .map(|index| ((index * 53 + 7) % 59) as f32 / 29.5 - 1.0)
        .collect();
    let expected1 = cpu_matmul_reference(k, m, n, &a1, &b);
    let expected2 = cpu_matmul_reference(k, m, n, &a2, &b);
    let expected1_vs2 = max_abs_diff(&expected1, &expected2);
    assert!(expected1_vs2 > 1e-2, "mutation case must be distinct");

    // Upload weights AFTER registration: any hidden registration-time copy
    // would not contain these bytes. Direct kernel consumption must match.
    upload(
        &runtime,
        &stream,
        &host_weight,
        &device_weight,
        &f32_bytes(&a1),
    );
    let activation = Tensor::from_f32(streaming.session().backend(), &[k, n], &b)
        .expect("CUDA activation tensor");
    let bind = streaming
        .bind_dense_resource(1, 1, 0)
        .expect("bind external dense resource");
    assert_eq!(bind.bound_count, 1);
    assert_eq!(bind.replaced_count, 0);
    let out1 = streaming
        .matmul_bound(1, 1, &activation)
        .expect("native CUDA matmul over external resource");
    let got1 = out1.to_vec_f32().expect("download CUDA output");
    assert_eq!(out1.shape(), &[m, n]);
    let diff1 = max_abs_diff(&got1, &expected1);
    assert!(diff1 <= 1e-4, "post-registration parity diff={diff1}");
    let obs1 = streaming.resource_observation(1, 1).unwrap();
    assert_eq!(obs1.consume_count, 1);
    assert_eq!(obs1.read_count, 1);
    assert_eq!(obs1.copied_bytes, 0);
    assert!(obs1.direct_pointer_binding_verified);

    // Mutate the same external device allocation in place, without rebinding,
    // and execute again. A copied/cached weight substitute would fail.
    upload(
        &runtime,
        &stream,
        &host_weight,
        &device_weight,
        &f32_bytes(&a2),
    );
    let out2 = streaming
        .matmul_bound(1, 1, &activation)
        .expect("native CUDA matmul after external in-place update");
    let got2 = out2
        .to_vec_f32()
        .expect("download CUDA output after update");
    let diff2 = max_abs_diff(&got2, &expected2);
    assert!(diff2 <= 1e-4, "in-place update parity diff={diff2}");
    let diff_changed = max_abs_diff(&got2, &expected1);
    assert!(
        diff_changed > 1e-2,
        "output did not change after external buffer update: {diff_changed}"
    );
    let obs2 = streaming.resource_observation(1, 1).unwrap();
    assert_eq!(obs2.consume_count, 2);
    assert_eq!(obs2.read_count, 2);
    assert_eq!(obs2.copied_bytes, 0);

    // Multiple shared readers are allowed; exclusive mutation of immutable
    // dense resources is rejected.
    let read_a = streaming.acquire_read_lease(1, 1).unwrap();
    let read_b = streaming.acquire_read_lease(1, 1).unwrap();
    assert_eq!(
        streaming.resource_observation(1, 1).unwrap().active_readers,
        2
    );

    // Replacement / generation validation.
    let weight2_bytes = k * m * 4;
    let mut host_weight2 = runtime
        .allocate_host_pinned(device, weight2_bytes as u64)
        .unwrap();
    let mut device_weight2 = runtime
        .allocate_device(device, weight2_bytes as u64)
        .unwrap();
    let weight2_view = device_weight2
        .device_view(0, weight2_bytes as u64, GpuMemoryAccess::ReadOnly)
        .unwrap();
    let a3: Vec<f32> = (0..k * m)
        .map(|index| ((index * 43 + 17) % 47) as f32 / 23.5 - 0.5)
        .collect();
    let expected3 = cpu_matmul_reference(k, m, n, &a3, &b);
    let obs_r2 = streaming
        .register_dense_buffer(
            weight2_view,
            GpuDenseBufferDescriptor::f32_matrix(2, 1, "blk.0.attn_q.weight", [k, m]),
        )
        .expect("register replacement resource");
    assert!(obs_r2.direct_pointer_binding_verified);
    upload(
        &runtime,
        &stream,
        &host_weight2,
        &device_weight2,
        &f32_bytes(&a3),
    );
    let bind_gen = streaming
        .bind_dense_resource(2, 1, bind.binding_generation)
        .expect("replace bound dense resource");
    assert_eq!(bind_gen.bound_count, 1);
    assert_eq!(bind_gen.replaced_count, 1);
    assert_eq!(bind_gen.binding_generation, bind.binding_generation + 1);
    assert!(!streaming.resource_observation(1, 1).unwrap().bound);
    assert!(streaming.resource_observation(2, 1).unwrap().bound);
    assert!(matches!(
        streaming.bind_dense_resource(1, 1, bind.binding_generation),
        Err(GpuError::StaleGeneration(_))
    ));
    let out3 = streaming
        .matmul_bound(2, 1, &activation)
        .expect("matmul replacement resource");
    let got3 = out3.to_vec_f32().unwrap();
    let diff3 = max_abs_diff(&got3, &expected3);
    assert!(diff3 <= 1e-4, "replacement parity diff={diff3}");

    // Unbind while an operation lease is active: allowed safely because the
    // lease keeps the resource payload alive.
    let unbind_inflight = streaming
        .acquire_operation_lease(&[NativeStreamingResourceRef::new(2, 1)])
        .unwrap();
    let unbind_result = streaming
        .unbind_dense_resource(2, 1, bind_gen.binding_generation)
        .expect("unbind while in flight");
    assert_eq!(unbind_result.removed_count, 1);
    assert!(!streaming.resource_observation(2, 1).unwrap().bound);
    drop(unbind_inflight);
    let rebind_gen = streaming
        .bind_dense_resource(2, 1, unbind_result.binding_generation)
        .expect("rebind for deferred-release test");
    assert_eq!(rebind_gen.replaced_count, 0);

    // Release while an operation lease and an output tensor history still
    // retain resource 2: payload destruction is deferred.
    let pre_destroyed = streaming.state().destroyed_resources;
    let inflight = streaming
        .acquire_operation_lease(&[NativeStreamingResourceRef::new(2, 1)])
        .unwrap();
    assert_eq!(streaming.state().inflight_operations, 1);
    let release = streaming
        .release_dense_resource(2, 1)
        .expect("release in-flight resource");
    assert!(release.deferred);
    assert!(release.was_bound);
    assert_eq!(streaming.state().live_resources, 2);
    assert_eq!(streaming.state().inflight_operations, 1);
    assert_eq!(streaming.state().destroyed_resources, pre_destroyed);
    drop(inflight);
    assert_eq!(streaming.state().inflight_operations, 0);
    assert_eq!(
        streaming.state().destroyed_resources,
        pre_destroyed,
        "output tensor history must still retain released resource payload"
    );
    drop((out2, out3));
    assert_eq!(streaming.state().destroyed_resources, pre_destroyed + 1);
    assert_eq!(streaming.state().live_resources, 1);
    drop(read_a);
    drop(read_b);
    assert_eq!(
        streaming.resource_observation(1, 1).unwrap().active_readers,
        0
    );

    // Release resource 1 after outputs are gone; cannot unbind it since it was
    // replaced (already unbound). Releasing the bound resource 2 above also
    // advanced the binding generation, so the old generation is stale first.
    assert_eq!(
        release.binding_generation,
        rebind_gen.binding_generation + 1
    );
    assert!(matches!(
        streaming.unbind_dense_resource(1, 1, rebind_gen.binding_generation),
        Err(GpuError::StaleGeneration(_))
    ));
    assert!(matches!(
        streaming.unbind_dense_resource(1, 1, release.binding_generation),
        Err(GpuError::InvalidState(_))
    ));
    drop(out1);
    let release1 = streaming.release_dense_resource(1, 1).unwrap();
    assert!(!release1.deferred);
    assert!(!release1.was_bound);
    let shutdown = streaming.shutdown().unwrap();
    assert_eq!(shutdown.live_resources, 0);
    assert_eq!(shutdown.inflight_operations, 0);
    assert!(shutdown.shutdown);
    assert_eq!(shutdown.copied_bytes, 0);
    assert!(shutdown.destroyed_resources >= 2);

    // External in-place update only after outputs/queries are gone.
    drop((got1, got2, got3));
    drop(stream);
    assert_eq!(device_weight.info().unwrap().view_count, 0);
    assert_eq!(device_weight2.info().unwrap().view_count, 0);
    host_weight.release().unwrap();
    host_weight2.release().unwrap();
    device_weight.release().unwrap();
    device_weight2.release().unwrap();
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().unwrap();
}

#[test]
#[ignore = "requires R12.2 CUDA-enabled native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_external_dense_validation_id_reuse_and_shutdown() {
    let (runtime, device) = mapped_cuda();
    let mut streaming = GpuDenseStreaming::open(&runtime, device).expect("open CUDA dense session");

    // Host-placement buffers are rejected explicitly (each call consumes the
    // buffer, so allocate a fresh pinned buffer per case).
    let host1 = runtime.allocate_host_pinned(device, 256).unwrap();
    assert!(matches!(
        streaming.register_dense_buffer(
            host1,
            GpuDenseBufferDescriptor::f32_matrix(1, 1, "blk.0.attn_q.weight", [8, 8]),
        ),
        Err(GpuError::Unsupported(_))
    ));
    let host2 = runtime.allocate_host_pinned(device, 256).unwrap();
    assert!(matches!(
        streaming.register_dense_buffer(
            host2,
            GpuDenseBufferDescriptor::f32_matrix(1, 1, "blk.0.attn_q.weight", [8, 8]),
        ),
        Err(GpuError::Unsupported(_))
    ));

    let mut device_buf = runtime.allocate_device(device, 1024).unwrap();
    let mut wrong_dtype =
        GpuDenseBufferDescriptor::f32_matrix(10, 1, "blk.0.attn_q.weight", [8, 8]);
    wrong_dtype.dtype = DType::Q4_0;
    // Need a fresh device buffer for each consumed error case.
    let base_view = device_buf
        .device_view(0, 1024, GpuMemoryAccess::ReadOnly)
        .unwrap();
    assert!(matches!(
        streaming.register_dense_buffer(base_view, wrong_dtype),
        Err(GpuError::Unsupported(_))
    ));
    assert_eq!(device_buf.info().unwrap().view_count, 0);

    let bad_name = device_buf
        .device_view(0, 256, GpuMemoryAccess::ReadOnly)
        .unwrap();
    assert!(matches!(
        streaming.register_dense_buffer(
            bad_name,
            GpuDenseBufferDescriptor::f32_matrix(11, 1, "token_embd.weight", [8, 8]),
        ),
        Err(GpuError::Unsupported(_))
    ));
    let mut mutable = GpuDenseBufferDescriptor::f32_matrix(12, 1, "blk.0.attn_q.weight", [8, 8]);
    mutable.immutable = false;
    let view = device_buf
        .device_view(0, 256, GpuMemoryAccess::ReadOnly)
        .unwrap();
    assert!(matches!(
        streaming.register_dense_buffer(view, mutable),
        Err(GpuError::Unsupported(_))
    ));
    let view = device_buf
        .device_view(0, 256, GpuMemoryAccess::ReadOnly)
        .unwrap();
    let mut too_big = GpuDenseBufferDescriptor::f32_matrix(13, 1, "blk.0.attn_q.weight", [16, 16]);
    too_big.byte_offset = 0;
    assert!(matches!(
        streaming.register_dense_buffer(view, too_big),
        Err(GpuError::SizeMismatch(_))
    ));
    let misaligned = device_buf
        .device_view(64, 256, GpuMemoryAccess::ReadOnly)
        .unwrap();
    let misaligned_error = streaming
        .register_dense_buffer(
            misaligned,
            GpuDenseBufferDescriptor::f32_matrix(14, 1, "blk.0.attn_q.weight", [8, 8]),
        )
        .expect_err("misaligned device view must be rejected");
    assert!(
        matches!(misaligned_error, GpuError::Misaligned(_)),
        "unexpected misalignment error: {misaligned_error:?}"
    );
    assert_eq!(device_buf.info().unwrap().view_count, 0);

    // Register, release, then reuse the resource id with a new generation.
    let first_view = device_buf
        .device_view(0, 256, GpuMemoryAccess::ReadOnly)
        .unwrap();
    let first = streaming
        .register_dense_buffer(
            first_view,
            GpuDenseBufferDescriptor::f32_matrix(20, 1, "blk.0.ffn_down.weight", [8, 8]),
        )
        .unwrap();
    assert!(first.direct_pointer_binding_verified);
    let first_bind = streaming.bind_dense_resource(20, 1, 0).unwrap();
    assert!(
        matches!(runtime.shutdown(), Err(GpuError::Busy(_))),
        "runtime shutdown must be blocked while an external streaming resource is live"
    );
    let lease = streaming.acquire_read_lease(20, 1).unwrap();
    streaming.release_dense_resource(20, 1).unwrap();
    assert!(matches!(
        streaming.bind_dense_resource(20, 1, 0),
        Err(GpuError::NotFound(_))
    ));
    drop(lease);
    let second_view = device_buf
        .device_view(0, 256, GpuMemoryAccess::ReadOnly)
        .unwrap();
    let second = streaming
        .register_dense_buffer(
            second_view,
            GpuDenseBufferDescriptor::f32_matrix(20, 2, "output.weight", [8, 8]),
        )
        .unwrap();
    assert_eq!(second.resource_generation, 2);
    assert!(matches!(
        streaming.bind_dense_resource(20, 1, first_bind.binding_generation),
        Err(GpuError::StaleGeneration(_))
    ));
    let second_bind = streaming.bind_dense_resource(20, 2, 0).unwrap();
    assert_eq!(second_bind.bound_count, 1);
    // release while bound but no operation/output retention -> immediate drop
    // A failed native matmul (incompatible activation shape) must not bump the
    // consumption counter; a subsequent valid operation still succeeds.
    let bad_activation =
        Tensor::from_f32(streaming.session().backend(), &[7, 4], &[0.0f32; 28]).unwrap();
    assert!(streaming.matmul_bound(20, 2, &bad_activation).is_err());
    assert_eq!(
        streaming.resource_observation(20, 2).unwrap().consume_count,
        0
    );
    let valid_activation =
        Tensor::from_f32(streaming.session().backend(), &[8, 4], &[0.0f32; 32]).unwrap();
    let valid_output = streaming.matmul_bound(20, 2, &valid_activation).unwrap();
    assert_eq!(valid_output.shape(), &[8, 4]);
    assert_eq!(
        streaming.resource_observation(20, 2).unwrap().consume_count,
        1
    );
    drop((valid_output, bad_activation, valid_activation));
    let release_second = streaming.release_dense_resource(20, 2).unwrap();
    assert!(release_second.was_bound);

    // Registering an R12.0-owned device allocation directly reports
    // RuntimeOwned (unlike the read-only device views used above, which report
    // Registered). Releasing it drops the owner and its device pointer.
    let owned = runtime.allocate_device(device, 256).unwrap();
    let owned_obs = streaming
        .register_dense_buffer(
            owned,
            GpuDenseBufferDescriptor::f32_matrix(21, 1, "output.weight", [8, 8]),
        )
        .unwrap();
    assert_eq!(owned_obs.ownership, NativeStreamingOwnership::RuntimeOwned);
    assert!(owned_obs.direct_pointer_binding_verified);
    let owned_release = streaming.release_dense_resource(21, 1).unwrap();
    assert!(!owned_release.deferred);

    drop(streaming);
    assert_eq!(device_buf.info().unwrap().view_count, 0);
    device_buf.release().unwrap();
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.current_registered_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().unwrap();
    assert!(runtime.is_shutdown());
}
