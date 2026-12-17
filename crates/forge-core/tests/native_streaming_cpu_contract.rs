//! CPU-safe contract checks for R12.3 native streaming exports.

use forge_core::{
    mul_mat_id, Backend, DType, GpuBackend, GpuDeviceKind, GpuError, GpuExpertBufferDescriptor,
    GpuExpertStreaming, GpuRuntime, Tensor, CUDA_EXPERT_STREAMING_CONTRACT_VERSION,
    NATIVE_STREAMING_RESOURCE_CONTRACT_VERSION,
};

#[allow(clippy::too_many_arguments)]
fn cpu_mul_mat_id_reference(
    weights: &[f32],
    activation: &[f32],
    ids: &[i32],
    k: usize,
    m: usize,
    n_expert: usize,
    n_used: usize,
    n_tokens: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n_used * n_tokens];
    for token in 0..n_tokens {
        for used in 0..n_used {
            let expert = ids[token * n_used + used] as usize;
            assert!(expert < n_expert);
            for row in 0..m {
                let mut sum = 0.0f32;
                for col in 0..k {
                    let weight = weights[expert * m * k + row * k + col];
                    sum += weight * activation[token * k + col];
                }
                out[row + used * m + token * n_used * m] = sum;
            }
        }
    }
    out
}

#[test]
fn cpu_mul_mat_id_matches_reference_and_checks_layout() {
    let backend = Backend::open_cpu().expect("CPU backend");
    let (k, m, n_expert, n_tokens, n_used) = (8usize, 4usize, 3usize, 2usize, 2usize);
    let weights: Vec<f32> = (0..k * m * n_expert)
        .map(|index| ((index * 13 + 5) % 29) as f32 / 14.5 - 1.0)
        .collect();
    let activation: Vec<f32> = (0..k * n_tokens)
        .map(|index| ((index * 7 + 3) % 23) as f32 / 11.5 - 1.0)
        .collect();
    let ids = [0i32, 2, 1, 0];
    let expected = cpu_mul_mat_id_reference(
        &weights,
        &activation,
        &ids,
        k,
        m,
        n_expert,
        n_used,
        n_tokens,
    );
    let w = Tensor::from_f32(&backend, &[k, m, n_expert], &weights).unwrap();
    let b = Tensor::from_f32(&backend, &[k, 1, n_tokens], &activation).unwrap();
    let id_tensor = Tensor::from_i32(&backend, &[n_used, n_tokens], &ids).unwrap();
    let out = mul_mat_id(&w, &b, &id_tensor).expect("CPU MUL_MAT_ID");
    assert_eq!(out.shape(), &[m, n_used, n_tokens]);
    let got = out.to_vec_f32().unwrap();
    let diff = got
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff <= 1e-5, "CPU MUL_MAT_ID parity diff={diff}");

    // Wrong ids dtype / rank must fail explicitly, never abort natively.
    let f32_ids = Tensor::from_f32(&backend, &[n_used, n_tokens], &[0.0, 1.0, 1.0, 0.0]).unwrap();
    assert!(mul_mat_id(&w, &b, &f32_ids).is_err());
    let bad_weight_shape = Tensor::from_f32(&backend, &[k, m], &weights[..k * m]).unwrap();
    assert!(mul_mat_id(&bad_weight_shape, &b, &id_tensor).is_err());
    assert_eq!(w.dtype(), DType::F32);
}

#[test]
fn expert_streaming_refuses_cpu_device_without_fallback() {
    assert_eq!(CUDA_EXPERT_STREAMING_CONTRACT_VERSION, 1);
    assert_eq!(NATIVE_STREAMING_RESOURCE_CONTRACT_VERSION, 1);
    let runtime = GpuRuntime::new().expect("GPU runtime");
    let cpu = runtime
        .devices()
        .expect("devices")
        .into_iter()
        .find(|device| device.backend == GpuBackend::Cpu && device.kind == GpuDeviceKind::Cpu)
        .expect("CPU device");
    let error = GpuExpertStreaming::open(&runtime, cpu.id)
        .expect_err("CPU device must never satisfy CUDA expert streaming");
    assert!(matches!(error, GpuError::Unsupported(_)), "{error:?}");
    let _descriptor = GpuExpertBufferDescriptor::new(
        1,
        1,
        "blk.0.ffn_gate_exps.weight",
        0,
        0,
        4,
        DType::F32,
        [8, 4],
    );
}
