//! Native cancellation-path test through the raw FFI boundary.
//!
//! Uses the committed tiny-dsv4 fixture. A user scheduler eval callback
//! cancels the graph after the actual top-k demand created an active window,
//! proving the native boundary reports `Cancelled`, releases the window and
//! aborts cleanly, and retries after the cancellation.

mod support;

use forge_sys as sys;
use std::ffi::{CStr, CString};
use std::os::raw::{c_int, c_void};
use std::ptr;

#[derive(Default)]
struct EvalState {
    cancel_enabled: bool,
    cancelled_once: bool,
}

#[derive(Default)]
struct ObserverState {
    demands: Vec<(u32, Vec<u32>)>,
    releases: Vec<(u32, u64, u32)>,
    next_window: u64,
}

unsafe extern "C" fn eval_callback(
    tensor: *mut sys::ggml_tensor,
    ask: bool,
    user_data: *mut c_void,
) -> bool {
    if user_data.is_null() || tensor.is_null() {
        return true;
    }
    // SAFETY: test harness passes &mut EvalState as user_data for the context
    // lifetime; callbacks execute synchronously on this thread.
    let state = unsafe { &mut *(user_data as *mut EvalState) };
    let name = unsafe {
        let pointer = sys::ggml_get_name(tensor);
        if pointer.is_null() {
            ""
        } else {
            CStr::from_ptr(pointer).to_str().unwrap_or("")
        }
    };
    if ask {
        name.starts_with("ffn_moe_weights-0")
    } else if name.starts_with("ffn_moe_weights-0") && state.cancel_enabled {
        state.cancel_enabled = false;
        state.cancelled_once = true;
        false
    } else {
        true
    }
}

unsafe extern "C" fn demand_callback(
    user_data: *mut c_void,
    layer: c_int,
    selected_experts: *const c_int,
    n_selected: c_int,
    _n_expert_used: c_int,
    unique_experts: *const c_int,
    n_unique: c_int,
    _n_tokens: c_int,
    _execution_generation: u64,
    out_window_id: *mut u64,
) -> c_int {
    if user_data.is_null() || out_window_id.is_null() || layer < 0 {
        return sys::expert::ERR_INVALID_ARGUMENT;
    }
    // SAFETY: harness-owned state for the synchronous callback lifetime.
    let state = unsafe { &mut *(user_data as *mut ObserverState) };
    let mut selected = Vec::new();
    if n_selected > 0 && !selected_experts.is_null() {
        let values = unsafe { std::slice::from_raw_parts(selected_experts, n_selected as usize) };
        selected.extend(values.iter().map(|value| *value as u32));
    }
    let mut unique = Vec::new();
    if n_unique > 0 && !unique_experts.is_null() {
        let values = unsafe { std::slice::from_raw_parts(unique_experts, n_unique as usize) };
        unique.extend(values.iter().map(|value| *value as u32));
    }
    state.demands.push((layer as u32, unique));
    let window_id = 100 + state.next_window;
    state.next_window += 1;
    unsafe { *out_window_id = window_id };
    0
}

unsafe extern "C" fn release_callback(
    user_data: *mut c_void,
    layer: c_int,
    window_id: u64,
    outcome: u32,
    _execution_generation: u64,
) -> c_int {
    if user_data.is_null() || layer < 0 {
        return sys::expert::ERR_INVALID_ARGUMENT;
    }
    // SAFETY: harness-owned state for the synchronous callback lifetime.
    let state = unsafe { &mut *(user_data as *mut ObserverState) };
    state.releases.push((layer as u32, window_id, outcome));
    0
}

fn decode_one(ctx: *mut sys::llama_context) -> c_int {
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
    // SAFETY: all pointers reference live stack arrays for the call.
    unsafe { sys::llama_decode(ctx, batch) }
}

#[test]
fn native_cancellation_after_demand_releases_window_and_retries_cleanly() {
    forge_core::model::set_log_quiet(true);
    let path = support::fixture_path("FORGE_TEST_MODEL_DSV4", support::TINY_DSV4);
    let path_c = CString::new(path.to_str().unwrap()).unwrap();
    let mut model_params = unsafe { sys::llama_model_default_params() };
    model_params.n_gpu_layers = 0;
    model_params.use_extra_bufts = false;
    // SAFETY: valid path and initialized params; NULL return is checked.
    let model = unsafe { sys::llama_model_load_from_file(path_c.as_ptr(), model_params) };
    assert!(!model.is_null(), "tiny-dsv4 fixture must load");
    assert!(unsafe { sys::llama_model_expert_contract_version() } >= 1);

    let mut eval_state = EvalState {
        cancel_enabled: true,
        cancelled_once: false,
    };
    let mut observer_state = ObserverState::default();
    let mut context_params = unsafe { sys::llama_context_default_params() };
    context_params.n_ctx = 64;
    context_params.n_batch = 32;
    context_params.n_ubatch = 32;
    context_params.n_threads = 1;
    context_params.n_threads_batch = 1;
    context_params.cb_eval = Some(eval_callback);
    context_params.cb_eval_user_data = (&mut eval_state as *mut EvalState).cast::<c_void>();
    // SAFETY: model is live; params initialized; NULL return checked.
    let ctx = unsafe { sys::llama_init_from_model(model, context_params) };
    assert!(!ctx.is_null(), "context creation must succeed");

    let observer = sys::llama_expert_demand_observer {
        on_demand: Some(demand_callback),
        on_release: Some(release_callback),
        user_data: (&mut observer_state as *mut ObserverState).cast::<c_void>(),
        reserved: 0,
    };
    // SAFETY: context is live and idle; observer/user_data outlive the call.
    assert_eq!(
        unsafe { sys::llama_context_set_expert_demand_observer(ctx, &observer) },
        sys::expert::OK
    );

    // First decode: top-k demand succeeds, then the user eval callback cancels
    // the graph after the top-k node. Native must cancel the active window.
    let status = decode_one(ctx);
    assert_eq!(status, 2, "native decode must report abort");
    assert!(eval_state.cancelled_once);
    assert_eq!(observer_state.demands.len(), 1);
    assert_eq!(observer_state.demands[0].0, 0);
    assert_eq!(observer_state.releases.len(), 1);
    assert_eq!(observer_state.releases[0].0, 0);
    assert_eq!(observer_state.releases[0].1, 100);
    assert_eq!(observer_state.releases[0].2, sys::expert::WINDOW_CANCELLED);

    let mut lifecycle = sys::llama_context_expert_lifecycle_state::default();
    // SAFETY: context live; out writable.
    assert_eq!(
        unsafe { sys::llama_context_expert_lifecycle_state(ctx, &mut lifecycle) },
        sys::expert::OK
    );
    assert_eq!(lifecycle.observer_installed, 1);
    assert_eq!(lifecycle.active_windows, 0);
    assert_eq!(lifecycle.demand_windows, 1);
    assert_eq!(lifecycle.completed_windows, 0);
    assert_eq!(lifecycle.failed_windows, 0);
    assert_eq!(lifecycle.cancelled_windows, 1);
    assert_eq!(lifecycle.aborted_executions, 1);
    assert_eq!(lifecycle.last_layer, 0);
    assert_eq!(lifecycle.last_window_id, 100);

    // Second decode: disable the cancellation; the same context retries at the
    // same position, completes the layer window and produces logits.
    let status = decode_one(ctx);
    assert_eq!(status, 0, "retry after cancellation must succeed");
    // tiny-dsv4 has two MoE layers; the retry completes both.
    assert_eq!(observer_state.demands.len(), 3);
    assert_eq!(observer_state.releases.len(), 3);
    assert_eq!(observer_state.releases[1].0, 0);
    assert_eq!(observer_state.releases[1].1, 101);
    assert_eq!(observer_state.releases[1].2, sys::expert::WINDOW_COMPLETED);
    assert_eq!(observer_state.releases[2].0, 1);
    assert_eq!(observer_state.releases[2].1, 102);
    assert_eq!(observer_state.releases[2].2, sys::expert::WINDOW_COMPLETED);
    // SAFETY: context live; logits exist for the flagged output token.
    let logits = unsafe { sys::llama_get_logits_ith(ctx, 0) };
    assert!(!logits.is_null());
    let values = unsafe { std::slice::from_raw_parts(logits, 32) };
    assert!(values.iter().all(|value| value.is_finite()));
    assert_eq!(
        unsafe { sys::llama_context_expert_lifecycle_state(ctx, &mut lifecycle) },
        sys::expert::OK
    );
    assert_eq!(lifecycle.active_windows, 0);
    assert_eq!(lifecycle.demand_windows, 3);
    assert_eq!(lifecycle.completed_windows, 2);
    assert_eq!(lifecycle.cancelled_windows, 1);
    assert_eq!(lifecycle.aborted_executions, 1);

    // Clearing the observer succeeds while idle.
    assert_eq!(
        unsafe { sys::llama_context_set_expert_demand_observer(ctx, ptr::null()) },
        sys::expert::OK
    );
    // SAFETY: context/model freed once.
    unsafe {
        sys::llama_free(ctx);
        sys::llama_model_free(model);
    }
}
