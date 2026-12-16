//! Raw-FFI regression tests for R11.3 boundary safety:
//! - out-of-range/null queries reject without UB;
//! - callback-scoped binding is allowed for the sole in-flight context;
//! - cross-context binding and observer mutation while busy are rejected;
//! - bound slices are consumed and lifecycle counters stay consistent.

mod support;

use forge_sys as sys;
use std::ffi::{CStr, CString};
use std::os::raw::{c_int, c_void};
use std::ptr;

struct CallbackState {
    ctx: *mut sys::llama_context,
    other_ctx: *mut sys::llama_context,
    layer0_tensors: Vec<(CString, usize)>,
    next_window: u64,
    dynamic_bind_rc: i32,
    busy_bind_rc: i32,
    clear_observer_rc: i32,
    demands: usize,
    releases: usize,
}

unsafe fn bind_zero_slices(
    ctx: *mut sys::llama_context,
    tensors: &[(CString, usize)],
    expert: i32,
) -> i32 {
    let zeros: Vec<Vec<u8>> = tensors.iter().map(|(_, bytes)| vec![0u8; *bytes]).collect();
    let bindings: Vec<sys::llama_expert_slice_binding> = tensors
        .iter()
        .zip(zeros.iter())
        .map(|((name, _), data)| sys::llama_expert_slice_binding {
            tensor_name: name.as_ptr(),
            expert,
            reserved: 0,
            data: data.as_ptr().cast::<c_void>(),
            size: data.len(),
        })
        .collect();
    let mut out = sys::llama_expert_bind_result::default();
    unsafe {
        sys::llama_context_bind_expert_slices(ctx, bindings.as_ptr(), bindings.len(), 0, &mut out)
    }
}

unsafe extern "C" fn demand_callback(
    user_data: *mut c_void,
    layer: c_int,
    _selected: *const c_int,
    _n_selected: c_int,
    _n_expert_used: c_int,
    unique_experts: *const c_int,
    n_unique: c_int,
    _n_tokens: c_int,
    _generation: u64,
    out_window_id: *mut u64,
) -> c_int {
    // SAFETY: test-owned state lives for the synchronous decode call.
    let state = unsafe { &mut *(user_data as *mut CallbackState) };
    state.demands += 1;
    let expert = if n_unique > 0 && !unique_experts.is_null() {
        unsafe { *unique_experts }
    } else {
        0
    };
    if layer == 0 {
        state.dynamic_bind_rc =
            unsafe { bind_zero_slices(state.ctx, &state.layer0_tensors, expert) };
        // A second idle context must not be allowed to mutate model bindings
        // while another context exists/has an execution in flight.
        if !state.other_ctx.is_null() {
            state.busy_bind_rc =
                unsafe { bind_zero_slices(state.other_ctx, &state.layer0_tensors, expert) };
        }
        // Removing the observer while busy must be refused.
        state.clear_observer_rc =
            unsafe { sys::llama_context_set_expert_demand_observer(state.ctx, ptr::null()) };
    }
    let window = 200 + state.next_window;
    state.next_window += 1;
    unsafe { *out_window_id = window };
    0
}

unsafe extern "C" fn release_callback(
    user_data: *mut c_void,
    _layer: c_int,
    _window_id: u64,
    _outcome: u32,
    _generation: u64,
) -> c_int {
    // SAFETY: test-owned state lives for the synchronous decode call.
    let state = unsafe { &mut *(user_data as *mut CallbackState) };
    state.releases += 1;
    0
}

fn decode_one(ctx: *mut sys::llama_context) -> i32 {
    let mut token = [1i32];
    let mut pos = [0i32];
    let mut n_seq_id = [1i32];
    let mut seq = [0i32];
    let mut seq_ptrs = [seq.as_mut_ptr()];
    let mut logits = [1i8];
    let batch = sys::llama_batch {
        n_tokens: 1,
        token: token.as_mut_ptr(),
        embd: ptr::null_mut(),
        pos: pos.as_mut_ptr(),
        n_seq_id: n_seq_id.as_mut_ptr(),
        seq_id: seq_ptrs.as_mut_ptr(),
        logits: logits.as_mut_ptr(),
    };
    unsafe { sys::llama_decode(ctx, batch) }
}

#[test]
fn ffi_queries_reject_invalid_inputs_and_callback_scoped_binding_is_exclusive() {
    forge_core::model::set_log_quiet(true);
    let path = support::fixture_path("FORGE_TEST_MODEL_DSV4", support::TINY_DSV4);
    let path_c = CString::new(path.to_str().unwrap()).unwrap();
    let mut model_params = unsafe { sys::llama_model_default_params() };
    model_params.n_gpu_layers = 0;
    model_params.use_extra_bufts = false;
    let model = unsafe { sys::llama_model_load_from_file(path_c.as_ptr(), model_params) };
    assert!(!model.is_null());

    let mut info = sys::llama_model_expert_info::default();
    let mut desc = sys::llama_model_tensor_expert_desc::default();
    let mut binding_info = sys::llama_expert_binding_info::default();
    let mut lifecycle = sys::llama_context_expert_lifecycle_state::default();
    // SAFETY: null/invalid arguments must return errors without dereferencing.
    unsafe {
        assert_eq!(
            sys::llama_model_expert_info(ptr::null(), &mut info),
            sys::expert::ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            sys::llama_model_expert_info(model, ptr::null_mut()),
            sys::expert::ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            sys::llama_model_expert_tensor_desc(model, -1, &mut desc),
            sys::expert::ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            sys::llama_model_expert_tensor_desc(model, 9999, &mut desc),
            sys::expert::ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            sys::llama_model_expert_tensor_desc(model, 0, ptr::null_mut()),
            sys::expert::ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            sys::llama_model_expert_binding_info(ptr::null(), 0, &mut binding_info),
            sys::expert::ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            sys::llama_model_expert_binding_query(model, ptr::null(), 0, &mut binding_info),
            sys::expert::ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            sys::llama_context_expert_lifecycle_state(ptr::null(), &mut lifecycle),
            sys::expert::ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            sys::llama_context_set_expert_demand_observer(ptr::null_mut(), ptr::null()),
            sys::expert::ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            sys::llama_context_bind_expert_slices(
                ptr::null_mut(),
                ptr::null(),
                0,
                0,
                ptr::null_mut()
            ),
            sys::expert::ERR_INVALID_ARGUMENT
        );
    }
    // SAFETY: model is live; R11.3 query must return valid information.
    assert_eq!(
        unsafe { sys::llama_model_expert_info(model, &mut info) },
        sys::expert::OK
    );
    assert_eq!(info.is_moe, 1);
    assert_eq!(info.n_expert, 2);

    let tensor_count = unsafe { sys::llama_model_expert_tensor_count(model) };
    assert!(tensor_count > 0);
    let mut layer0_tensors = Vec::new();
    for index in 0..tensor_count {
        let mut raw = sys::llama_model_tensor_expert_desc::default();
        // SAFETY: index is in range; raw is writable.
        assert_eq!(
            unsafe { sys::llama_model_expert_tensor_desc(model, index, &mut raw) },
            sys::expert::OK
        );
        if raw.layer == 0 && raw.kind == sys::expert::TENSOR_ROUTED {
            let name = unsafe { CStr::from_ptr(raw.name.as_ptr()) };
            layer0_tensors.push((name.to_owned(), raw.slice_bytes as usize));
        }
    }
    assert_eq!(layer0_tensors.len(), 3, "gate/up/down on layer 0");

    let mut context_params = unsafe { sys::llama_context_default_params() };
    context_params.n_ctx = 64;
    context_params.n_batch = 32;
    context_params.n_ubatch = 32;
    context_params.n_threads = 1;
    context_params.n_threads_batch = 1;
    let ctx1 = unsafe { sys::llama_init_from_model(model, context_params) };
    assert!(!ctx1.is_null());

    // Invalid observer with one null callback is rejected without clearing the
    // existing (none) state.
    let invalid_observer = sys::llama_expert_demand_observer {
        on_demand: None,
        on_release: Some(release_callback),
        user_data: ptr::null_mut(),
        reserved: 0,
    };
    // SAFETY: context live; invalid struct is readable.
    assert_eq!(
        unsafe { sys::llama_context_set_expert_demand_observer(ctx1, &invalid_observer) },
        sys::expert::ERR_INVALID_ARGUMENT
    );

    let mut state = CallbackState {
        ctx: ctx1,
        other_ctx: ptr::null_mut(),
        layer0_tensors: layer0_tensors.clone(),
        next_window: 0,
        dynamic_bind_rc: sys::expert::ERR_ABORTED,
        busy_bind_rc: sys::expert::ERR_ABORTED,
        clear_observer_rc: sys::expert::ERR_ABORTED,
        demands: 0,
        releases: 0,
    };
    let observer = sys::llama_expert_demand_observer {
        on_demand: Some(demand_callback),
        on_release: Some(release_callback),
        user_data: (&mut state as *mut CallbackState).cast::<c_void>(),
        reserved: 0,
    };
    // SAFETY: context live and idle; state outlives the decode call.
    assert_eq!(
        unsafe { sys::llama_context_set_expert_demand_observer(ctx1, &observer) },
        sys::expert::OK
    );

    let status = decode_one(ctx1);
    assert_eq!(
        status, 0,
        "decode with callback-scoped binding must succeed"
    );
    // SAFETY: context live; synchronize releases the execution lease so the
    // second idle context can perform the post-decode unbind.
    unsafe { sys::llama_synchronize(ctx1) };
    assert_eq!(state.demands, 2, "two MoE layers");
    assert_eq!(state.releases, 2);
    assert_eq!(state.dynamic_bind_rc, sys::expert::OK);
    assert_eq!(
        state.clear_observer_rc,
        sys::expert::ERR_BUSY,
        "observer removal while busy must fail busy"
    );
    let binding_count = unsafe { sys::llama_model_expert_binding_count(model) };
    assert_eq!(binding_count, 3);
    for index in 0..binding_count {
        let mut binding = sys::llama_expert_binding_info::default();
        assert_eq!(
            unsafe { sys::llama_model_expert_binding_info(model, index, &mut binding) },
            sys::expert::OK
        );
        assert!(binding.bound == 1);
        assert!(binding.consume_count > 0, "bound slice must be consumed");
        assert_eq!(
            binding.effective_placement,
            sys::expert::PLACEMENT_HOST_BOUND_SLAB
        );
    }
    let mut raw_lifecycle = sys::llama_context_expert_lifecycle_state::default();
    assert_eq!(
        unsafe { sys::llama_context_expert_lifecycle_state(ctx1, &mut raw_lifecycle) },
        sys::expert::OK
    );
    assert_eq!(raw_lifecycle.observer_installed, 1);
    assert_eq!(raw_lifecycle.active_windows, 0);
    assert_eq!(raw_lifecycle.completed_windows, 2);
    assert_eq!(raw_lifecycle.failed_windows, 0);
    assert_eq!(raw_lifecycle.aborted_executions, 0);

    // The sole idle context can unbind after the execution quiesces.
    let mut result = sys::llama_expert_bind_result::default();
    assert_eq!(
        unsafe { sys::llama_context_unbind_all_experts(ctx1, 0, &mut result) },
        sys::expert::OK
    );
    assert_eq!(result.removed_count, 3);
    assert_eq!(unsafe { sys::llama_model_expert_binding_count(model) }, 0);
    assert_eq!(
        unsafe { sys::llama_context_set_expert_demand_observer(ctx1, ptr::null()) },
        sys::expert::OK
    );

    // With multiple contexts alive, callback-scoped binding must refuse for
    // both the decoding context and another idle context; the decode still
    // proceeds with default model storage when the callback returns success.
    let ctx2 = unsafe { sys::llama_init_from_model(model, context_params) };
    assert!(!ctx2.is_null());
    let ctx3 = unsafe { sys::llama_init_from_model(model, context_params) };
    assert!(!ctx3.is_null());
    let mut state2 = CallbackState {
        ctx: ctx3,
        other_ctx: ctx2,
        layer0_tensors,
        next_window: 100,
        dynamic_bind_rc: sys::expert::ERR_ABORTED,
        busy_bind_rc: sys::expert::ERR_ABORTED,
        clear_observer_rc: sys::expert::ERR_ABORTED,
        demands: 0,
        releases: 0,
    };
    let observer2 = sys::llama_expert_demand_observer {
        on_demand: Some(demand_callback),
        on_release: Some(release_callback),
        user_data: (&mut state2 as *mut CallbackState).cast::<c_void>(),
        reserved: 0,
    };
    assert_eq!(
        unsafe { sys::llama_context_set_expert_demand_observer(ctx3, &observer2) },
        sys::expert::OK
    );
    assert_eq!(decode_one(ctx3), 0);
    unsafe { sys::llama_synchronize(ctx3) };
    assert_eq!(state2.demands, 2);
    assert_eq!(state2.releases, 2);
    assert_eq!(
        state2.dynamic_bind_rc,
        sys::expert::ERR_BUSY,
        "callback bind with another context alive must fail busy"
    );
    assert_eq!(
        state2.busy_bind_rc,
        sys::expert::ERR_BUSY,
        "cross-context binding while a context is in flight must fail busy"
    );
    assert_eq!(state2.clear_observer_rc, sys::expert::ERR_BUSY);
    assert_eq!(unsafe { sys::llama_model_expert_binding_count(model) }, 0);
    let mut raw_lifecycle2 = sys::llama_context_expert_lifecycle_state::default();
    assert_eq!(
        unsafe { sys::llama_context_expert_lifecycle_state(ctx3, &mut raw_lifecycle2) },
        sys::expert::OK
    );
    assert_eq!(raw_lifecycle2.active_windows, 0);
    assert_eq!(raw_lifecycle2.completed_windows, 2);
    assert_eq!(raw_lifecycle2.failed_windows, 0);
    assert_eq!(
        unsafe { sys::llama_context_set_expert_demand_observer(ctx3, ptr::null()) },
        sys::expert::OK
    );

    unsafe {
        sys::llama_free(ctx1);
        sys::llama_free(ctx2);
        sys::llama_free(ctx3);
        sys::llama_model_free(model);
    }
}
