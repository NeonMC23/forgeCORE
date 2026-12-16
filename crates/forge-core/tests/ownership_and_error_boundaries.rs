//! Ownership and FFI-boundary error checks.
//!
//! These complement `tensor_basics`/`quant_backend_graph` with cases that
//! specifically exercise the retention DAG across dropped locals and the
//! path-validation boundary before any native model load.

use std::path::PathBuf;

use forge_core::{add, mul, Backend, Model, Tensor};

fn open_test_cpu() -> Backend {
    let backend = Backend::open_cpu().expect("CPU backend must open");
    backend
        .set_cpu_threads(1)
        .expect("single-threaded CPU for determinism");
    backend
}

#[test]
fn op_result_outlives_dropped_inputs_and_backend_handle() {
    let result = {
        let backend = open_test_cpu();
        let a = Tensor::from_f32(&backend, &[2], &[1.0, 2.0]).expect("a");
        let b = Tensor::from_f32(&backend, &[2], &[3.0, 4.0]).expect("b");
        let sum = add(&a, &b).expect("sum");
        // a, b and backend drop here; the result must retain their storage
        // and its backend/context history for later reads and downstream ops.
        sum
    };
    assert_eq!(result.to_vec_f32().expect("download"), vec![4.0, 6.0]);
    let squared = mul(&result, &result).expect("downstream op");
    assert_eq!(squared.to_vec_f32().expect("download"), vec![16.0, 36.0]);
}

#[cfg(unix)]
#[test]
fn model_load_rejects_non_utf8_and_interior_nul_paths_before_ffi() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    let non_utf8 = PathBuf::from(OsStr::from_bytes(b"bad-\xff-model.gguf"));
    let error = Model::load(&non_utf8).expect_err("non-UTF-8 path must fail");
    let message = error.to_string();
    assert!(
        message.starts_with("invalid: ") && message.contains("UTF-8"),
        "unexpected non-UTF-8 path error: {message}"
    );

    let nul = PathBuf::from(OsStr::from_bytes(b"bad\0model.gguf"));
    let error = Model::load(&nul).expect_err("NUL path must fail");
    let message = error.to_string();
    assert!(
        message.starts_with("invalid: ") && message.contains("interior NUL"),
        "unexpected NUL path error: {message}"
    );
}
