//! R11.9 raw-FFI cancellation/early-termination test for streamed expert
//! resources. A user scheduler eval callback aborts the graph after the
//! actual top-k demand callback registered and bound an external expert
//! resource; native must deliver a `Cancelled` release, retire the resource,
//! leave zero active windows/resources, and allow retry.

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
    ctx: *mut sys::llama_context,
    buffers: Vec<Vec<u8>>,
    pending: Vec<(u64, u64)>,
    demands: Vec<(u32, u32)>,
    releases: Vec<(u32, u64, u32)>,
    next_resource: u64,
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
    // SAFETY: harness-owned state lives for the synchronous decode call.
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
    _selected_experts: *const c_int,
    _n_selected: c_int,
    _n_expert_used: c_int,
    unique_experts: *const c_int,
    n_unique: c_int,
    _n_tokens: c_int,
    _execution_generation: u64,
    out_window_id: *mut u64,
) -> c_int {
    if user_data.is_null() || out_window_id.is_null() || layer < 0 || n_unique <= 0 {
        return sys::expert::ERR_INVALID_ARGUMENT;
    }
    // SAFETY: harness-owned state lives for the synchronous callback.
    let state = unsafe { &mut *(user_data as *mut ObserverState) };
    if unique_experts.is_null() || state.ctx.is_null() {
        return sys::expert::ERR_INVALID_ARGUMENT;
    }
    let expert = unsafe { *unique_experts };
    if expert < 0 {
        return sys::expert::ERR_INVALID_ARGUMENT;
    }
    state.demands.push((layer as u32, expert as u32));
    let id = state.next_resource;
    state.next_resource += 1;
    let window = state.next_window;
    state.next_window += 1;
    let tensor_name = CString::new(format!("blk.{}.ffn_gate_exps.weight", layer)).unwrap();
    // tiny-qwen2moe F32 routed slice: ne [16, 8, 4] => nb[2] = 512 bytes.
    let mut buffer = vec![0u8; 512];
    buffer[0] = 1;
    let data = buffer.as_ptr().cast::<c_void>();
    state.buffers.push(buffer);
    let desc = sys::llama_stream_resource_desc {
        resource_id: id,
        generation: 1,
        byte_size: 512,
        alignment: 1,
        tensor_name: tensor_name.as_ptr(),
        data,
        expert,
        layer: -1,
        kind: sys::stream::RESOURCE_EXPERT,
        access: sys::stream::ACCESS_READ,
        reserved: 0,
    };
    let rc = unsafe { sys::llama_context_stream_register_resource(state.ctx, &desc) };
    if rc != sys::stream::OK {
        return sys::expert::ERR_CALLBACK;
    }
    let reference = sys::llama_stream_resource_ref {
        resource_id: id,
        generation: 1,
        kind: sys::stream::RESOURCE_EXPERT,
        reserved: 0,
    };
    let mut out = sys::llama_stream_bind_result::default();
    let rc = unsafe { sys::llama_context_stream_bind_resource(state.ctx, &reference, 0, &mut out) };
    if rc != sys::stream::OK {
        return sys::expert::ERR_CALLBACK;
    }
    state.pending.push((id, 1));
    unsafe { *out_window_id = window };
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
    // SAFETY: harness-owned state lives for the synchronous callback.
    let state = unsafe { &mut *(user_data as *mut ObserverState) };
    state.releases.push((layer as u32, window_id, outcome));
    while let Some((id, generation)) = state.pending.pop() {
        let reference = sys::llama_stream_resource_ref {
            resource_id: id,
            generation,
            kind: sys::stream::RESOURCE_EXPERT,
            reserved: 0,
        };
        let mut out = sys::llama_stream_bind_result::default();
        let rc = unsafe {
            sys::llama_context_stream_unbind_resource(state.ctx, &reference, 0, &mut out)
        };
        if rc != sys::stream::OK {
            return sys::expert::ERR_CALLBACK;
        }
        let rc = unsafe {
            sys::llama_context_stream_unregister_resource(state.ctx, &reference, 0, &mut out)
        };
        if rc != sys::stream::OK {
            return sys::expert::ERR_CALLBACK;
        }
    }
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
fn native_streaming_cancellation_retires_resources_and_retries() {
    forge_core::model::set_log_quiet(true);
    let path = support::fixture_path("FORGE_TEST_MODEL_QWEN2MOE", support::TINY_QWEN2MOE);
    let path_c = CString::new(path.to_str().unwrap()).unwrap();
    let mut model_params = unsafe { sys::llama_model_default_params() };
    model_params.n_gpu_layers = 0;
    model_params.use_extra_bufts = false;
    // SAFETY: valid path and initialized params; NULL return checked.
    let model = unsafe { sys::llama_model_load_from_file(path_c.as_ptr(), model_params) };
    assert!(!model.is_null(), "tiny-qwen2moe fixture must load");

    let mut eval_state = EvalState {
        cancel_enabled: true,
        cancelled_once: false,
    };
    let mut observer_state = ObserverState {
        next_resource: 900,
        next_window: 20,
        ..ObserverState::default()
    };
    let mut context_params = unsafe { sys::llama_context_default_params() };
    context_params.n_ctx = 64;
    context_params.n_batch = 16;
    context_params.n_ubatch = 16;
    context_params.n_threads = 1;
    context_params.n_threads_batch = 1;
    context_params.cb_eval = Some(eval_callback);
    context_params.cb_eval_user_data = (&mut eval_state as *mut EvalState).cast::<c_void>();
    // SAFETY: model live; params initialized; NULL return checked.
    let ctx = unsafe { sys::llama_init_from_model(model, context_params) };
    assert!(!ctx.is_null(), "context creation must succeed");
    observer_state.ctx = ctx;

    let observer = sys::llama_expert_demand_observer {
        on_demand: Some(demand_callback),
        on_release: Some(release_callback),
        user_data: (&mut observer_state as *mut ObserverState).cast::<c_void>(),
        reserved: 0,
    };
    // SAFETY: context live and idle; observer/user_data outlive the decode.
    assert_eq!(
        unsafe { sys::llama_context_set_expert_demand_observer(ctx, &observer) },
        sys::expert::OK
    );

    // First decode: demand binds an external expert resource, then the user
    // eval callback cancels the graph. Native must deliver Cancelled release,
    // and the release callback unbinds/unregisters the resource.
    let status = decode_one(ctx);
    assert_eq!(status, 2, "native decode must report abort");
    assert!(eval_state.cancelled_once);
    assert_eq!(observer_state.demands.len(), 1);
    assert_eq!(observer_state.demands[0].0, 0);
    assert_eq!(observer_state.releases.len(), 1);
    assert_eq!(observer_state.releases[0].0, 0);
    assert_eq!(observer_state.releases[0].1, 20);
    assert_eq!(observer_state.releases[0].2, sys::expert::WINDOW_CANCELLED);
    assert!(
        observer_state.pending.is_empty(),
        "release must retire resource"
    );

    let mut raw_state = sys::llama_streaming_state::default();
    // SAFETY: context live; out writable.
    assert_eq!(
        unsafe { sys::llama_context_streaming_state(ctx, &mut raw_state) },
        sys::stream::OK
    );
    assert_eq!(raw_state.active_windows, 0);
    assert_eq!(raw_state.registered_expert_resources, 0);
    assert_eq!(raw_state.bound_expert_resources, 0);
    assert_eq!(raw_state.total_copy_bytes, 0);
    let mut lifecycle = sys::llama_context_expert_lifecycle_state::default();
    assert_eq!(
        unsafe { sys::llama_context_expert_lifecycle_state(ctx, &mut lifecycle) },
        sys::expert::OK
    );
    assert_eq!(lifecycle.active_windows, 0);
    assert_eq!(lifecycle.cancelled_windows, 1);
    assert_eq!(lifecycle.aborted_executions, 1);

    // Retry the same position without cancellation; both MoE layers complete,
    // resources are consumed and retired, and logits are finite.
    let status = decode_one(ctx);
    assert_eq!(status, 0, "retry after cancellation must succeed");
    assert_eq!(observer_state.demands.len(), 3, "two MoE layers on retry");
    assert_eq!(observer_state.releases.len(), 3);
    for release in &observer_state.releases[1..] {
        assert_eq!(release.2, sys::expert::WINDOW_COMPLETED);
    }
    assert!(observer_state.pending.is_empty());
    // SAFETY: context live; logits exist for the flagged output token.
    let logits = unsafe { sys::llama_get_logits_ith(ctx, 0) };
    assert!(!logits.is_null());
    let values = unsafe { std::slice::from_raw_parts(logits, 32) };
    assert!(values.iter().all(|value| value.is_finite()));
    assert_eq!(
        unsafe { sys::llama_context_streaming_state(ctx, &mut raw_state) },
        sys::stream::OK
    );
    assert_eq!(raw_state.active_windows, 0);
    assert_eq!(raw_state.registered_expert_resources, 0);
    assert_eq!(raw_state.bound_expert_resources, 0);
    assert!(raw_state.total_expert_consumptions > 0);
    assert_eq!(raw_state.total_copy_bytes, 0);
    assert_eq!(
        unsafe { sys::llama_context_expert_lifecycle_state(ctx, &mut lifecycle) },
        sys::expert::OK
    );
    assert_eq!(lifecycle.active_windows, 0);
    assert_eq!(lifecycle.cancelled_windows, 1);

    // SAFETY: context/model freed once after use.
    unsafe {
        sys::llama_free(ctx);
        sys::llama_model_free(model);
    }
}
