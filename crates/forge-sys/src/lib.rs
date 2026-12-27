//! Raw FFI bindings to the pinned upstream llama.cpp/ggml C API.
//!
//! This crate is the **only** place that talks to C. It exposes opaque
//! handle types, `#[repr(C)]` parameter structs, constants mirroring the
//! upstream enums, and `unsafe` `extern "C"` declarations — nothing else.
//! All safety reasoning lives in `forge-core`, which wraps these bindings.
//!
//! Bindings target the pinned upstream llama.cpp baseline `b13531`
//! (commit `517de4be6d22b2a9d6612a384d8d4520ba519cd5`); only the minimum
//! surface `forge-core` needs is bound (see `docs/PIVOT.md`).
//!
//! This crate is an implementation detail of `forge-core` and is not a stable
//! direct consumer API. `build.rs` requires the pinned patched headers,
//! verifies every bound symbol declaration, and compiles a C ABI probe against
//! those headers; generated constants and compile-time assertions reject any
//! `#[repr(C)]` layout or enum-constant drift at build time (see
//! `docs/API_COMPATIBILITY.md`).

#![allow(non_camel_case_types)]

use std::ffi::c_void;
use std::os::raw::{c_char, c_int, c_longlong};

// ---------------------------------------------------------------------------
// Opaque handle types (never dereferenced; passed by pointer only)
// ---------------------------------------------------------------------------

macro_rules! opaque {
    ($($name:ident),* $(,)?) => {$(
        #[repr(C)]
        pub struct $name {
            _private: [u8; 0],
        }
    )*};
}

opaque! {
    ggml_context,
    ggml_tensor,
    ggml_cgraph,
    ggml_backend,
    ggml_backend_reg,
    ggml_backend_dev,
    ggml_backend_buffer,
    ggml_backend_buffer_type,
    llama_model,
    llama_vocab,
    llama_context,
    llama_memory_i,
    llama_sampler,
}

/// `ggml_backend_t` — pointer to an opaque backend instance.
pub type ggml_backend_t = *mut ggml_backend;
/// `ggml_backend_reg_t` — pointer to an opaque backend registration.
pub type ggml_backend_reg_t = *mut ggml_backend_reg;
/// `ggml_backend_dev_t` — pointer to an opaque backend device.
pub type ggml_backend_dev_t = *mut ggml_backend_dev;
/// `ggml_backend_buffer_type_t` — borrowed buffer-type handle (owned by
/// the backend or device that produced it; never freed by callers).
pub type ggml_backend_buffer_type_t = *mut ggml_backend_buffer_type;
/// `ggml_backend_graph_plan_t` — opaque execution plan (`void *`
/// upstream); freed with [`ggml_backend_graph_plan_free`].
pub type ggml_backend_graph_plan_t = *mut c_void;
/// `llama_memory_t` — the context-owned memory object (`llama.h`).
/// Borrowed from the context via `llama_get_memory`; NULL when the
/// model architecture has no memory (e.g. BERT encoders). Must never
/// outlive its context; `forge-core` models this as a borrow.
pub type llama_memory_t = *mut llama_memory_i;

// ---------------------------------------------------------------------------
// Constants mirroring upstream enums (plain C enums, i32-compatible)
// ---------------------------------------------------------------------------

/// `enum ggml_type` values bound by `forge-core` (`ggml.h`).
pub mod ggml_type {
    pub const F32: i32 = 0;
    pub const F16: i32 = 1;
    pub const Q4_0: i32 = 2;
    pub const Q4_1: i32 = 3;
    pub const Q5_0: i32 = 6;
    pub const Q5_1: i32 = 7;
    pub const Q8_0: i32 = 8;
    pub const Q8_1: i32 = 9;
    pub const Q2_K: i32 = 10;
    pub const Q3_K: i32 = 11;
    pub const Q4_K: i32 = 12;
    pub const Q5_K: i32 = 13;
    pub const Q6_K: i32 = 14;
    pub const Q8_K: i32 = 15;
    pub const I8: i32 = 24;
    pub const I16: i32 = 25;
    pub const I32: i32 = 26;
    pub const F64: i32 = 28;
    pub const BF16: i32 = 30;
    pub const MXFP4: i32 = 39;
}

/// `enum ggml_backend_dev_type` values (`ggml-backend.h`).
pub mod dev_type {
    pub const CPU: i32 = 0;
    pub const GPU: i32 = 1;
    pub const IGPU: i32 = 2;
    pub const ACCEL: i32 = 3;
    pub const META: i32 = 4;
}

/// `enum ggml_status` values (`ggml.h`).
pub mod status {
    pub const ALLOC_FAILED: i32 = -2;
    pub const FAILED: i32 = -1;
    pub const SUCCESS: i32 = 0;
    pub const ABORTED: i32 = 1;
}

/// `enum llama_vocab_type` values (`llama.h`).
pub mod vocab_type {
    pub const NONE: i32 = 0;
    pub const SPM: i32 = 1;
    pub const BPE: i32 = 2;
    pub const WPM: i32 = 3;
    pub const UGM: i32 = 4;
    pub const RWKV: i32 = 5;
    pub const PLAMO2: i32 = 6;
    pub const TEST: i32 = 7;
}

/// `enum llama_token_attr` bitmask values (`llama.h`).
pub mod token_attr {
    pub const UNDEFINED: i32 = 0;
    pub const UNKNOWN: i32 = 1;
    pub const UNUSED: i32 = 2;
    pub const NORMAL: i32 = 4;
    pub const CONTROL: i32 = 8;
    pub const USER_DEFINED: i32 = 16;
    pub const BYTE: i32 = 32;
    pub const NORMALIZED: i32 = 64;
    pub const LSTRIP: i32 = 128;
    pub const RSTRIP: i32 = 256;
    pub const SINGLE_WORD: i32 = 512;
}

/// `enum llama_split_mode` values (`llama.h`).
pub mod split_mode {
    pub const NONE: i32 = 0;
    pub const LAYER: i32 = 1;
    pub const ROW: i32 = 2;
    pub const TENSOR: i32 = 3;
}

/// `enum llama_load_mode` values (`llama.h`).
///
/// `LLAMA_LOAD_MODE_DIRECT_IO` (4) is deliberately unbound: no
/// `forge-core` API selects it. `MMAP_NO_PREFETCH` (5) is supplied by
/// the documented ordered native patch series in `patches/` (manifest at
/// `patches/native-manifest.json`).
pub mod load_mode {
    pub const AUTO: i32 = -1;
    pub const NONE: i32 = 0;
    pub const MMAP: i32 = 1;
    pub const MLOCK: i32 = 2;
    pub const MMAP_MLOCK: i32 = 3;
    pub const MMAP_NO_PREFETCH: i32 = 5;
}

/// `enum llama_pooling_type` values (`llama.h`).
pub mod pooling_type {
    pub const UNSPECIFIED: i32 = -1;
    pub const NONE: i32 = 0;
    pub const MEAN: i32 = 1;
    pub const CLS: i32 = 2;
    pub const LAST: i32 = 3;
    pub const RANK: i32 = 4;
}

/// `enum llama_attention_type` values (`llama.h`).
pub mod attention_type {
    pub const UNSPECIFIED: i32 = -1;
    pub const CAUSAL: i32 = 0;
    pub const NON_CAUSAL: i32 = 1;
}

/// `enum llama_flash_attn_type` values (`llama.h`).
pub mod flash_attn_type {
    pub const AUTO: i32 = -1;
    pub const DISABLED: i32 = 0;
    pub const ENABLED: i32 = 1;
}

/// `enum llama_rope_type` values (`llama.h`; non-canonical ids alias
/// the `GGML_ROPE_TYPE_*` defines in `ggml.h`). `forge-core` uses
/// these only to refuse position shifts on multi-position models
/// (`MROPE`/`IMROPE` carry 4 positions per embedding and upstream
/// aborts shifts there).
pub mod rope_type {
    pub const NONE: i32 = -1;
    pub const NORM: i32 = 0;
    pub const NEOX: i32 = 2;
    pub const MROPE: i32 = 8;
    pub const VISION: i32 = 24;
    pub const IMROPE: i32 = 40;
}

/// `LLAMA_TOKEN_NULL` (`llama.h`): sentinel for "no such special token".
pub const LLAMA_TOKEN_NULL: c_int = -1;

/// `LLAMA_DEFAULT_SEED` (`llama.h`): requests a random RNG seed from
/// samplers that take a seed.
pub const LLAMA_DEFAULT_SEED: u32 = 0xFFFF_FFFF;

// ---------------------------------------------------------------------------
// #[repr(C)] parameter structs (field order matches the upstream headers)
// ---------------------------------------------------------------------------

/// `struct ggml_init_params` (`ggml.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ggml_init_params {
    pub mem_size: usize,
    pub mem_buffer: *mut c_void,
    pub no_alloc: bool,
}

/// `struct ggml_backend_dev_caps` (`ggml-backend.h`): functionality
/// flags for one registry device. Plain data (6 bytes); `forge-core`
/// copies it out by value and never stores the pointers.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ggml_backend_dev_caps {
    pub r#async: bool,
    pub host_buffer: bool,
    pub buffer_from_host_ptr: bool,
    pub events: bool,
    pub mmap_support: bool,
    pub fast_async_host_input: bool,
}

/// `struct ggml_backend_dev_props` (`ggml-backend.h`): the full
/// property block for one registry device. `name`/`description` are
/// borrowed static strings; `device_id` is NULL when unknown.
/// `forge-core` copies every field out immediately.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ggml_backend_dev_props {
    pub name: *const c_char,
    pub description: *const c_char,
    pub memory_free: usize,
    pub memory_total: usize,
    pub type_: c_int,
    pub device_id: *const c_char,
    pub caps: ggml_backend_dev_caps,
}

/// `struct llama_buffer_memory_info` from the pinned read-only memory
/// breakdown bridge. Names are fixed-size, NUL-terminated copies.
#[repr(C)]
pub struct llama_buffer_memory_info {
    pub buffer_type: [c_char; 128],
    pub device_name: [c_char; 128],
    pub model_bytes: usize,
    pub context_bytes: usize,
    pub compute_bytes: usize,
}

impl Default for llama_buffer_memory_info {
    fn default() -> Self {
        Self {
            buffer_type: [0; 128],
            device_name: [0; 128],
            model_bytes: 0,
            context_bytes: 0,
            compute_bytes: 0,
        }
    }
}

/// `struct llama_tensor_storage_info` from the pinned read-only
/// tensor-to-buffer introspection bridge.
#[repr(C)]
pub struct llama_tensor_storage_info {
    pub name: [c_char; 160],
    pub buffer_type: [c_char; 128],
    pub device_name: [c_char; 128],
    pub type_name: [c_char; 32],
    pub layer: i32,
    pub buffer_index: i32,
    pub is_host: u8,
    pub file_backed: u8,
    pub tensor_bytes: u64,
    pub tensor_offset: u64,
    pub buffer_bytes: u64,
}

impl Default for llama_tensor_storage_info {
    fn default() -> Self {
        Self {
            name: [0; 160],
            buffer_type: [0; 128],
            device_name: [0; 128],
            type_name: [0; 32],
            layer: -1,
            buffer_index: -1,
            is_host: 0,
            file_backed: 0,
            tensor_bytes: 0,
            tensor_offset: u64::MAX,
            buffer_bytes: 0,
        }
    }
}

/// Independent staged layer storage descriptors.
#[repr(C)]
pub struct llama_staged_tensor_info {
    pub name: [c_char; 160],
    pub device_ptr: u64,
    pub bytes: u64,
    pub layer: i32,
}

impl Default for llama_staged_tensor_info {
    fn default() -> Self {
        Self {
            name: [0; 160],
            device_ptr: 0,
            bytes: 0,
            layer: -1,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct llama_staging_state {
    pub graph_phase: u32,
    pub graph_invalidated: u32,
    pub resident_layers: u32,
    pub pending_layers: u32,
    pub resident_bytes: u64,
    pub pending_bytes: u64,
    pub pool_bytes: u64,
    pub pool_limit_bytes: u64,
    pub pool_buffers: u64,
    pub commit_count: u64,
    pub standby_bytes: u64,
    pub standby_limit_bytes: u64,
    pub standby_layers: u64,
    pub standby_hits: u64,
    pub allocation_count: u64,
    pub release_count: u64,
    pub reuse_count: u64,
    pub staging_failures: u64,
    pub graph_invalidation_count: u64,
    pub graph_rebuild_count: u64,
    pub scheduler_reset_count: u64,
    pub graph_build_ns: u64,
    pub last_graph_build_ns: u64,
    pub invalidation_failures: u64,
    pub quiescence_wait_ns: u64,
    pub last_quiescence_wait_ns: u64,
    pub eviction_supported: u32,
    pub allocation_reuse_supported: u32,
    pub transfer_compute_overlap_supported: u32,
    pub reserved2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct llama_staged_layer_info {
    pub layer: i32,
    pub tensor_count: i32,
    pub device_bytes: u64,
    pub graph_substitutions: u64,
    pub promoted_from_standby: u32,
    pub reserved: u32,
}

/// Native expert-boundary status/kind constants (`llama.h`).
pub mod expert {
    pub const TENSOR_OTHER: i32 = 0;
    pub const TENSOR_ROUTED: i32 = 1;
    pub const TENSOR_SHARED: i32 = 2;

    pub const PLACEMENT_MODEL_STORAGE: u32 = 0;
    pub const PLACEMENT_HOST_BOUND_SLAB: u32 = 1;

    pub const OK: i32 = 0;
    pub const ERR_INVALID_ARGUMENT: i32 = -1;
    pub const ERR_NOT_MOE: i32 = -2;
    pub const ERR_UNKNOWN_TENSOR: i32 = -3;
    pub const ERR_NOT_ROUTED: i32 = -4;
    pub const ERR_EXPERT_RANGE: i32 = -5;
    pub const ERR_SIZE_MISMATCH: i32 = -6;
    pub const ERR_UNSUPPORTED_LAYOUT: i32 = -7;
    pub const ERR_BUSY: i32 = -8;
    pub const ERR_ALLOCATION: i32 = -9;
    pub const ERR_DUPLICATE: i32 = -10;
    pub const ERR_NOT_BOUND: i32 = -11;
    pub const ERR_CALLBACK: i32 = -12;
    pub const ERR_ABORTED: i32 = -13;
    pub const ERR_STALE_GENERATION: i32 = -14;
    pub const ERR_UNSUPPORTED_BACKEND: i32 = -15;

    pub const WINDOW_COMPLETED: u32 = 0;
    pub const WINDOW_CANCELLED: u32 = 1;
}

/// `struct llama_model_expert_info` (`llama.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct llama_model_expert_info {
    pub is_moe: i32,
    pub n_expert: i32,
    pub n_expert_used: i32,
    pub n_layer: i32,
    pub routed_tensor_count: i32,
    pub shared_tensor_count: i32,
    pub binding_generation: u64,
    pub observer_contract_version: u32,
    pub reserved: u32,
}

/// `struct llama_model_tensor_expert_desc` (`llama.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct llama_model_tensor_expert_desc {
    pub name: [c_char; 160],
    pub layer: i32,
    pub kind: i32,
    pub tensor_type: i32,
    pub n_expert: i32,
    pub ne: [i64; 4],
    pub nb: [u64; 4],
    pub slice_bytes: u64,
    pub tensor_bytes: u64,
    pub host_buffer: u32,
    pub repacked: u32,
    pub contiguous: u32,
    pub bindable: u32,
}

impl Default for llama_model_tensor_expert_desc {
    fn default() -> Self {
        Self {
            name: [0; 160],
            layer: -1,
            kind: 0,
            tensor_type: 0,
            n_expert: 0,
            ne: [0; 4],
            nb: [0; 4],
            slice_bytes: 0,
            tensor_bytes: 0,
            host_buffer: 0,
            repacked: 0,
            contiguous: 0,
            bindable: 0,
        }
    }
}

/// `struct llama_expert_slice_binding` (`llama.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct llama_expert_slice_binding {
    pub tensor_name: *const c_char,
    pub expert: i32,
    pub reserved: i32,
    pub data: *const c_void,
    pub size: usize,
}

/// `struct llama_expert_slice_ref` (`llama.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct llama_expert_slice_ref {
    pub tensor_name: *const c_char,
    pub expert: i32,
    pub reserved: i32,
}

/// `struct llama_expert_bind_result` (`llama.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct llama_expert_bind_result {
    pub binding_generation: u64,
    pub copied_bytes: u64,
    pub released_bytes: u64,
    pub bound_count: u32,
    pub replaced_count: u32,
    pub removed_count: u32,
    pub reserved: u32,
}

/// `struct llama_expert_binding_info` (`llama.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct llama_expert_binding_info {
    pub tensor_name: [c_char; 160],
    pub layer: i32,
    pub expert: i32,
    pub bytes: u64,
    pub binding_generation: u64,
    pub consume_count: u64,
    pub bound: u32,
    pub effective_placement: u32,
}

impl Default for llama_expert_binding_info {
    fn default() -> Self {
        Self {
            tensor_name: [0; 160],
            layer: -1,
            expert: -1,
            bytes: 0,
            binding_generation: 0,
            consume_count: 0,
            bound: 0,
            effective_placement: 0,
        }
    }
}

/// `llama_expert_demand_callback` (`llama.h`).
pub type llama_expert_demand_callback = Option<
    unsafe extern "C" fn(
        user_data: *mut c_void,
        layer: c_int,
        selected_experts: *const c_int,
        n_selected: c_int,
        n_expert_used: c_int,
        unique_experts: *const c_int,
        n_unique: c_int,
        n_tokens: c_int,
        execution_generation: u64,
        out_window_id: *mut u64,
    ) -> c_int,
>;

/// `llama_expert_release_callback` (`llama.h`).
pub type llama_expert_release_callback = Option<
    unsafe extern "C" fn(
        user_data: *mut c_void,
        layer: c_int,
        window_id: u64,
        outcome: u32,
        execution_generation: u64,
    ) -> c_int,
>;

/// `struct llama_expert_demand_observer` (`llama.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct llama_expert_demand_observer {
    pub on_demand: llama_expert_demand_callback,
    pub on_release: llama_expert_release_callback,
    pub user_data: *mut c_void,
    pub reserved: u32,
}

/// `struct llama_context_expert_lifecycle_state` (`llama.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct llama_context_expert_lifecycle_state {
    pub observer_installed: u32,
    pub active_windows: u32,
    pub context_id: u64,
    pub execution_generation: u64,
    pub demand_windows: u64,
    pub completed_windows: u64,
    pub failed_windows: u64,
    pub cancelled_windows: u64,
    pub aborted_executions: u64,
    pub last_layer: i32,
    pub last_status: i32,
    pub last_window_id: u64,
}

/// `struct llama_paged_kv_block` (`llama.h`): externally owned host KV block.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct llama_paged_kv_block {
    pub id: u64,
    pub generation: u64,
    pub k: *mut c_void,
    pub v: *mut c_void,
    pub k_bytes: usize,
    pub v_bytes: usize,
    pub immutable: u32,
    pub reserved: u32,
}

/// `LLAMA_PAGED_KV_BLOCK_FLAG_EXTERNAL_DEVICE` (`llama.h`): K/V pointers are
/// external CUDA device pointers on a CUDA-offloaded model.
pub const PAGED_KV_BLOCK_FLAG_EXTERNAL_DEVICE: u32 = 1 << 0;

/// `struct llama_paged_kv_state` (`llama.h`): paged-KV context facts.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct llama_paged_kv_state {
    pub contract_version: u32,
    pub block_tokens: u32,
    pub n_layer: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
    pub head_dim_k: u32,
    pub head_dim_v: u32,
    pub type_k: u32,
    pub type_v: u32,
    pub registered_blocks: u32,
    pub active_sequences: u32,
    pub native_attention_paged: u32,
    pub total_block_reads: u64,
    pub total_token_writes: u64,
    pub last_table_generation: u64,
    pub reserved: u64,
}

/// `struct llama_paged_kv_sequence_info` (`llama.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct llama_paged_kv_sequence_info {
    pub generation: u64,
    pub reserved: u64,
    pub committed_tokens: u32,
    pub capacity_tokens: u32,
    pub n_blocks: u32,
    pub reserved2: u32,
}

/// `llama_paged_kv_status` (`llama.h`) values.
pub mod paged_kv_status {
    pub const OK: i32 = 0;
    pub const INVALID_ARGUMENT: i32 = -1;
    pub const BUSY: i32 = -2;
    pub const UNSUPPORTED: i32 = -3;
    pub const STALE_GENERATION: i32 = -4;
    pub const MISSING_BLOCK: i32 = -5;
    pub const ALLOCATION_FAILED: i32 = -6;
    pub const INVALID_STATE: i32 = -7;
}

/// `struct llama_model_tensor_buft_override` (`llama.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct llama_model_tensor_buft_override {
    pub pattern: *const c_char,
    pub buft: ggml_backend_buffer_type_t,
}

/// `struct llama_model_params` (`llama.h`). Construct via
/// [`llama_model_default_params`], never by hand.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct llama_model_params {
    // `ggml_backend_dev_t *`: NULL (default device selection) or a
    // NULL-terminated array of registry-borrowed device handles.
    pub devices: *mut ggml_backend_dev_t,
    pub tensor_buft_overrides: *const c_void,
    pub n_gpu_layers: i32,
    pub split_mode: i32,
    pub load_mode: i32,
    pub lazy_mode: i32,
    pub main_gpu: i32,
    pub tensor_split: *const f32,
    pub progress_callback: Option<unsafe extern "C" fn(f32, *mut c_void) -> bool>,
    pub progress_callback_user_data: *mut c_void,
    pub kv_overrides: *const c_void,
    pub vocab_only: bool,
    pub check_tensors: bool,
    pub use_extra_bufts: bool,
    pub no_host: bool,
    pub no_alloc: bool,
    pub load_mtp: bool,
}

/// `struct llama_tensor_mapping` (`llama.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct llama_tensor_mapping {
    pub name: *const c_char,
    pub file_backed: i32,
    pub mapping_index: i32,
    pub mapping_size: u64,
    pub offset: u64,
    pub size: u64,
    pub page_size: u64,
    pub page_start: u64,
    pub page_end: u64,
    pub mapping_id: u64,
    pub mapping_generation: u64,
    pub file_path: *const c_char,
    pub file_size: u64,
}

/// `struct llama_page_sample_result` (`llama.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct llama_page_sample_result {
    pub requested_pages: u64,
    pub sampled_pages: u64,
    pub resident_pages: u64,
    pub nonresident_pages: u64,
    pub unknown_pages: u64,
    pub failed_pages: u64,
    pub page_size: u64,
    pub max_pages: u64,
    pub mapping_id: u64,
    pub mapping_generation: u64,
    pub mapping_size: u64,
    pub tensor_offset: u64,
    pub tensor_size: u64,
    pub page_start: u64,
    pub page_end: u64,
    pub page_states: *mut u8,
    pub page_offsets: *mut u64,
    pub state_capacity: u64,
    pub states_written: u64,
    pub truncated: u32,
    pub error: u32,
}

/// `struct llama_model_lifetime_state` (`llama.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct llama_model_lifetime_state {
    pub instance_id: u64,
    pub active_contexts: u64,
    pub inflight_contexts: u64,
    pub quiescent: u32,
    pub reserved: u32,
}

/// `struct llama_context_lifetime_state` (`llama.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct llama_context_lifetime_state {
    pub context_id: u64,
    pub execution_generation: u64,
    pub inflight: u32,
    pub synchronized: u32,
}

/// `struct llama_model_page_release_result` (`llama.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct llama_model_page_release_result {
    pub released_bytes: u64,
    pub skipped_shared_bytes: u64,
    pub non_file_backed_tensors: u64,
    pub selected_tensors: u64,
}

/// `ggml_log_callback` (`ggml.h`); also used by `llama_log_set`.
pub type ggml_log_callback =
    Option<unsafe extern "C" fn(level: c_int, text: *const c_char, user_data: *mut c_void)>;

/// `ggml_backend_sched_eval_callback` (`ggml-backend.h`). Only carried
/// inside [`llama_context_params`], never called from Rust.
pub type ggml_sched_eval_callback =
    Option<unsafe extern "C" fn(t: *mut ggml_tensor, ask: bool, user_data: *mut c_void) -> bool>;

/// CPU node-dispatch callback (`llama.h`). Called once per dispatched CPU
/// graph node before workers enter the kernel.
pub type llama_node_dispatch_callback = Option<
    unsafe extern "C" fn(
        node: *mut ggml_tensor,
        node_index: c_int,
        node_count: c_int,
        n_threads: c_int,
        user_data: *mut c_void,
    ),
>;

/// `ggml_abort_callback` (`ggml.h`). Only carried inside
/// [`llama_context_params`], never installed from Rust.
pub type ggml_abort_callback = Option<unsafe extern "C" fn(data: *mut c_void) -> bool>;

/// `llama_stream_resource_kind` / `llama_stream_resource_access` /
/// `llama_stream_placement` values (`llama.h`, R11.8 contract version 1).
pub mod stream {
    pub const RESOURCE_NONE: u32 = 0;
    pub const RESOURCE_EXPERT: u32 = 1;
    pub const RESOURCE_DENSE: u32 = 2;
    pub const RESOURCE_PAGED_KV: u32 = 3;

    pub const ACCESS_READ: u32 = 1;
    pub const ACCESS_WRITE: u32 = 2;

    pub const PLACEMENT_MODEL_STORAGE: u32 = 0;
    pub const PLACEMENT_EXTERNAL_HOST: u32 = 1;
    pub const PLACEMENT_EXTERNAL_DEVICE: u32 = 2;

    pub const RESOURCE_FLAG_EXTERNAL_DEVICE: u64 = 1;

    pub const OK: i32 = 0;
    pub const INVALID_ARGUMENT: i32 = -1;
    pub const UNSUPPORTED: i32 = -2;
    pub const BUSY: i32 = -3;
    pub const STALE_GENERATION: i32 = -4;
    pub const DUPLICATE: i32 = -5;
    pub const NOT_FOUND: i32 = -6;
    pub const SIZE_MISMATCH: i32 = -7;
    pub const UNSUPPORTED_LAYOUT: i32 = -8;
    pub const ALLOCATION_FAILED: i32 = -9;
    pub const NOT_BOUND: i32 = -10;
    pub const CONFLICT: i32 = -11;
}

/// `struct llama_stream_resource_desc` (`llama.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct llama_stream_resource_desc {
    pub resource_id: u64,
    pub generation: u64,
    pub byte_size: u64,
    pub alignment: u64,
    pub tensor_name: *const c_char,
    pub data: *const c_void,
    pub expert: i32,
    pub layer: i32,
    pub kind: u32,
    pub access: u32,
    pub reserved: u64,
}

/// `struct llama_stream_resource_ref` (`llama.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct llama_stream_resource_ref {
    pub resource_id: u64,
    pub generation: u64,
    pub kind: u32,
    pub reserved: u32,
}

/// `struct llama_stream_bind_result` (`llama.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct llama_stream_bind_result {
    pub binding_generation: u64,
    pub bound_count: u64,
    pub replaced_count: u64,
    pub removed_count: u64,
    pub copied_bytes: u64,
    pub released_bytes: u64,
}

/// `struct llama_stream_resource_info` (`llama.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct llama_stream_resource_info {
    pub resource_id: u64,
    pub resource_generation: u64,
    pub binding_generation: u64,
    pub byte_size: u64,
    pub consume_count: u64,
    pub copied_bytes: u64,
    pub read_count: u64,
    pub write_count: u64,
    pub kind: u32,
    pub bound: u32,
    pub immutable: u32,
    pub placement: u32,
    pub expert: i32,
    pub layer: i32,
    pub ref_count: u32,
    pub reserved: u32,
    pub tensor_name: [c_char; 160],
}

impl Default for llama_stream_resource_info {
    fn default() -> Self {
        Self {
            resource_id: 0,
            resource_generation: 0,
            binding_generation: 0,
            byte_size: 0,
            consume_count: 0,
            copied_bytes: 0,
            read_count: 0,
            write_count: 0,
            kind: 0,
            bound: 0,
            immutable: 0,
            placement: 0,
            expert: -1,
            layer: -1,
            ref_count: 0,
            reserved: 0,
            tensor_name: [0; 160],
        }
    }
}

/// `struct llama_streaming_state` (`llama.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct llama_streaming_state {
    pub context_id: u64,
    pub execution_generation: u64,
    pub model_binding_generation: u64,
    pub total_expert_consumptions: u64,
    pub total_dense_consumptions: u64,
    pub paged_block_reads: u64,
    pub paged_token_writes: u64,
    pub last_table_generation: u64,
    pub total_copy_bytes: u64,
    pub reserved: u64,
    pub contract_version: u32,
    pub inflight: u32,
    pub synchronized: u32,
    pub active_windows: u32,
    pub registered_expert_resources: u32,
    pub bound_expert_resources: u32,
    pub registered_dense_resources: u32,
    pub bound_dense_resources: u32,
    pub paged_registered_blocks: u32,
    pub paged_active_sequences: u32,
}

/// `struct llama_expert_fallback_state` (`llama.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct llama_expert_fallback_state {
    pub fallback_consumptions: u64,
    pub fallback_bytes: u64,
    pub total_routed_tensors: u64,
    pub tracked_tensors: u64,
    pub bound_experts: u64,
    pub total_experts: u64,
    pub reserved: u64,
    pub contract_version: u32,
    pub reserved2: u32,
}

/// `struct llama_expert_fallback_tensor_info` (`llama.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct llama_expert_fallback_tensor_info {
    pub slice_bytes: u64,
    pub fallback_consumptions: u64,
    pub fallback_bytes: u64,
    pub bound_experts: u64,
    pub total_experts: u64,
    pub layer: i32,
    pub reserved: u32,
    pub tensor_name: [c_char; 160],
}

impl Default for llama_expert_fallback_tensor_info {
    fn default() -> Self {
        Self {
            slice_bytes: 0,
            fallback_consumptions: 0,
            fallback_bytes: 0,
            bound_experts: 0,
            total_experts: 0,
            layer: -1,
            reserved: 0,
            tensor_name: [0; 160],
        }
    }
}

/// `struct llama_batch` (`llama.h`).
///
/// Always built by `forge-core` from owned `Vec`s whose storage
/// outlives every decode call; the struct itself is a by-value view.
/// `embd` stays NULL (token batches only); `seq_id` entries point at
/// `forge-core`-owned sequence ids.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct llama_batch {
    pub n_tokens: c_int,
    pub token: *mut c_int,
    pub embd: *mut f32,
    pub pos: *mut c_int,
    pub n_seq_id: *mut c_int,
    pub seq_id: *mut *mut c_int,
    pub logits: *mut i8,
}

/// `struct llama_context_params` (`llama.h`). Construct via
/// [`llama_context_default_params`], never by hand. Pointer-typed
/// fields the phase-1 API does not use keep their upstream defaults.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct llama_context_params {
    pub n_ctx: u32,
    pub n_batch: u32,
    pub n_ubatch: u32,
    pub n_seq_max: u32,
    pub n_rs_seq: u32,
    pub n_outputs_max: u32,
    pub n_outputs_max_per_seq: u32,
    pub n_threads: c_int,
    pub n_threads_batch: c_int,
    pub ctx_type: c_int,
    pub rope_scaling_type: c_int,
    pub pooling_type: c_int,
    pub attention_type: c_int,
    pub flash_attn_type: c_int,
    pub rope_freq_base: f32,
    pub rope_freq_scale: f32,
    pub yarn_ext_factor: f32,
    pub yarn_attn_factor: f32,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub yarn_orig_ctx: u32,
    pub cb_eval: ggml_sched_eval_callback,
    pub cb_eval_user_data: *mut c_void,
    pub type_k: c_int,
    pub type_v: c_int,
    pub moe_cache_size: usize,
    pub moe_cache_cpu_share: f32,
    pub abort_callback: ggml_abort_callback,
    pub abort_callback_data: *mut c_void,
    pub embeddings: bool,
    pub offload_kqv: bool,
    pub no_perf: bool,
    pub op_offload: bool,
    pub swa_full: bool,
    pub kv_unified: bool,
    pub samplers: *mut c_void,
    pub n_samplers: usize,
    pub ctx_other: *mut llama_context,
    pub paged_kv: bool,
}

/// `struct llama_token_data` (`llama.h`): one sampling candidate.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct llama_token_data {
    pub id: c_int,
    pub logit: f32,
    pub p: f32,
}

/// `struct llama_token_data_array` (`llama.h`): candidate set a sampler
/// chain mutates in place (`size` shrinks as filters apply; `selected`
/// is the chosen *index*, not a token id).
///
/// Always built by `forge-core` from an owned `Vec<llama_token_data>`
/// that outlives the `apply` call; `selected` starts at -1.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct llama_token_data_array {
    pub data: *mut llama_token_data,
    pub size: usize,
    pub selected: i64,
    pub sorted: bool,
}

/// `struct llama_sampler_chain_params` (`llama.h`). Construct via
/// [`llama_sampler_chain_default_params`], never by hand.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct llama_sampler_chain_params {
    pub no_perf: bool,
}

// Generated from the actual pinned C headers by `build.rs`; compile-time
// assertions fail the build if any mirrored layout or enum constant drifts.
include!(concat!(env!("OUT_DIR"), "/native_abi.rs"));

// ---------------------------------------------------------------------------
// extern "C" declarations
// ---------------------------------------------------------------------------

unsafe extern "C" {
    // -- ggml.h: context / tensor / graph -----------------------------------
    pub fn ggml_init(params: ggml_init_params) -> *mut ggml_context;
    pub fn ggml_free(ctx: *mut ggml_context);
    pub fn ggml_new_tensor(
        ctx: *mut ggml_context,
        type_: c_int,
        n_dims: c_int,
        ne: *const c_longlong,
    ) -> *mut ggml_tensor;
    pub fn ggml_add(
        ctx: *mut ggml_context,
        a: *mut ggml_tensor,
        b: *mut ggml_tensor,
    ) -> *mut ggml_tensor;
    pub fn ggml_mul_mat(
        ctx: *mut ggml_context,
        a: *mut ggml_tensor,
        b: *mut ggml_tensor,
    ) -> *mut ggml_tensor;
    pub fn ggml_build_forward_expand(cgraph: *mut ggml_cgraph, tensor: *mut ggml_tensor);
    pub fn ggml_tensor_overhead() -> usize;
    pub fn ggml_nelements(tensor: *const ggml_tensor) -> i64;
    pub fn ggml_nbytes(tensor: *const ggml_tensor) -> usize;
    pub fn ggml_status_to_string(status: c_int) -> *const c_char;
    pub fn ggml_log_set(log_callback: ggml_log_callback, user_data: *mut c_void);
    // -- ggml.h: dtype facts (pure table lookups; total for valid
    // type ids, which `DType` guarantees; `row_size` additionally
    // debug-asserts block divisibility, prevalidated by callers) ----
    pub fn ggml_blck_size(type_: c_int) -> c_longlong;
    pub fn ggml_type_size(type_: c_int) -> usize;
    pub fn ggml_row_size(type_: c_int, ne: c_longlong) -> usize;
    pub fn ggml_is_quantized(type_: c_int) -> bool;
    // -- ggml.h: tensor metadata (pure predicates/getters off live
    // tensors; total) ----------------------------------------------
    pub fn ggml_n_dims(tensor: *const ggml_tensor) -> c_int;
    pub fn ggml_is_contiguous(tensor: *const ggml_tensor) -> bool;
    pub fn ggml_is_view(tensor: *const ggml_tensor) -> bool;
    pub fn ggml_get_name(tensor: *const ggml_tensor) -> *const c_char;
    pub fn ggml_set_name(tensor: *mut ggml_tensor, name: *const c_char) -> *mut ggml_tensor;
    pub fn ggml_op_desc(tensor: *const ggml_tensor) -> *const c_char;
    // -- ggml.h: shape ops (constructors; every assert below is
    // prevalidated in `forge-core`, see the Phase-6 report) ---------
    pub fn ggml_reshape_1d(
        ctx: *mut ggml_context,
        a: *mut ggml_tensor,
        ne0: c_longlong,
    ) -> *mut ggml_tensor;
    pub fn ggml_reshape_2d(
        ctx: *mut ggml_context,
        a: *mut ggml_tensor,
        ne0: c_longlong,
        ne1: c_longlong,
    ) -> *mut ggml_tensor;
    pub fn ggml_reshape_3d(
        ctx: *mut ggml_context,
        a: *mut ggml_tensor,
        ne0: c_longlong,
        ne1: c_longlong,
        ne2: c_longlong,
    ) -> *mut ggml_tensor;
    pub fn ggml_reshape_4d(
        ctx: *mut ggml_context,
        a: *mut ggml_tensor,
        ne0: c_longlong,
        ne1: c_longlong,
        ne2: c_longlong,
        ne3: c_longlong,
    ) -> *mut ggml_tensor;
    pub fn ggml_view_1d(
        ctx: *mut ggml_context,
        a: *mut ggml_tensor,
        ne0: c_longlong,
        offset: usize,
    ) -> *mut ggml_tensor;
    pub fn ggml_view_2d(
        ctx: *mut ggml_context,
        a: *mut ggml_tensor,
        ne0: c_longlong,
        ne1: c_longlong,
        nb1: usize,
        offset: usize,
    ) -> *mut ggml_tensor;
    pub fn ggml_view_3d(
        ctx: *mut ggml_context,
        a: *mut ggml_tensor,
        ne0: c_longlong,
        ne1: c_longlong,
        ne2: c_longlong,
        nb1: usize,
        nb2: usize,
        offset: usize,
    ) -> *mut ggml_tensor;
    pub fn ggml_view_4d(
        ctx: *mut ggml_context,
        a: *mut ggml_tensor,
        ne0: c_longlong,
        ne1: c_longlong,
        ne2: c_longlong,
        ne3: c_longlong,
        nb1: usize,
        nb2: usize,
        nb3: usize,
        offset: usize,
    ) -> *mut ggml_tensor;
    pub fn ggml_transpose(ctx: *mut ggml_context, a: *mut ggml_tensor) -> *mut ggml_tensor;
    pub fn ggml_permute(
        ctx: *mut ggml_context,
        a: *mut ggml_tensor,
        axis0: c_int,
        axis1: c_int,
        axis2: c_int,
        axis3: c_int,
    ) -> *mut ggml_tensor;
    pub fn ggml_cont(ctx: *mut ggml_context, a: *mut ggml_tensor) -> *mut ggml_tensor;
    pub fn ggml_concat(
        ctx: *mut ggml_context,
        a: *mut ggml_tensor,
        b: *mut ggml_tensor,
        dim: c_int,
    ) -> *mut ggml_tensor;
    // -- ggml.h: compute ops (constructors; asserts prevalidated in
    // `forge-core`; compute-side dispatch audited per op, see the
    // Phase-6 report) ------------------------------------------------
    pub fn ggml_sub(
        ctx: *mut ggml_context,
        a: *mut ggml_tensor,
        b: *mut ggml_tensor,
    ) -> *mut ggml_tensor;
    pub fn ggml_mul(
        ctx: *mut ggml_context,
        a: *mut ggml_tensor,
        b: *mut ggml_tensor,
    ) -> *mut ggml_tensor;
    pub fn ggml_div(
        ctx: *mut ggml_context,
        a: *mut ggml_tensor,
        b: *mut ggml_tensor,
    ) -> *mut ggml_tensor;
    pub fn ggml_scale(ctx: *mut ggml_context, a: *mut ggml_tensor, s: f32) -> *mut ggml_tensor;
    pub fn ggml_sqr(ctx: *mut ggml_context, a: *mut ggml_tensor) -> *mut ggml_tensor;
    pub fn ggml_sqrt(ctx: *mut ggml_context, a: *mut ggml_tensor) -> *mut ggml_tensor;
    pub fn ggml_silu(ctx: *mut ggml_context, a: *mut ggml_tensor) -> *mut ggml_tensor;
    pub fn ggml_rms_norm(ctx: *mut ggml_context, a: *mut ggml_tensor, eps: f32)
        -> *mut ggml_tensor;
    pub fn ggml_norm(ctx: *mut ggml_context, a: *mut ggml_tensor, eps: f32) -> *mut ggml_tensor;
    pub fn ggml_soft_max(ctx: *mut ggml_context, a: *mut ggml_tensor) -> *mut ggml_tensor;
    pub fn ggml_mul_mat_id(
        ctx: *mut ggml_context,
        as_: *mut ggml_tensor,
        b: *mut ggml_tensor,
        ids: *mut ggml_tensor,
    ) -> *mut ggml_tensor;
    pub fn ggml_soft_max_ext(
        ctx: *mut ggml_context,
        a: *mut ggml_tensor,
        mask: *mut ggml_tensor,
        scale: f32,
        max_bias: f32,
    ) -> *mut ggml_tensor;
    pub fn ggml_rope_ext(
        ctx: *mut ggml_context,
        a: *mut ggml_tensor,
        b: *mut ggml_tensor,
        c: *mut ggml_tensor,
        n_dims: c_int,
        mode: c_int,
        n_ctx_orig: c_int,
        freq_base: f32,
        freq_scale: f32,
        ext_factor: f32,
        attn_factor: f32,
        beta_fast: f32,
        beta_slow: f32,
    ) -> *mut ggml_tensor;
    pub fn ggml_get_rows(
        ctx: *mut ggml_context,
        a: *mut ggml_tensor,
        b: *mut ggml_tensor,
    ) -> *mut ggml_tensor;
    pub fn ggml_cast(ctx: *mut ggml_context, a: *mut ggml_tensor, type_: c_int)
        -> *mut ggml_tensor;
    // -- ggml.h: graph sizing / introspection ------------------------
    // `new_graph_custom` NULL-dereferences its context allocation on
    // failure (release SEGV / debug abort), so `forge-core` sizes the
    // graph context with `graph_overhead_custom` exactly and still
    // NULL-checks. `graph_node` asserts only the lower bound, so
    // `forge-core` bounds-checks both ends. `n_nodes`/`get_tensor`
    // are total.
    pub fn ggml_new_graph_custom(
        ctx: *mut ggml_context,
        size: usize,
        grads: bool,
    ) -> *mut ggml_cgraph;
    pub fn ggml_graph_overhead_custom(size: usize, grads: bool) -> usize;
    pub fn ggml_graph_n_nodes(cgraph: *mut ggml_cgraph) -> c_int;
    pub fn ggml_graph_node(cgraph: *mut ggml_cgraph, i: c_int) -> *mut ggml_tensor;
    pub fn ggml_graph_get_tensor(
        cgraph: *const ggml_cgraph,
        name: *const c_char,
    ) -> *mut ggml_tensor;

    // -- ggml-backend.h: devices / buffers / execution ----------------------
    pub fn ggml_backend_load_all();
    pub fn ggml_backend_reg_count() -> usize;
    pub fn ggml_backend_reg_get(index: usize) -> ggml_backend_reg_t;
    pub fn ggml_backend_reg_name(reg: ggml_backend_reg_t) -> *const c_char;
    pub fn ggml_backend_reg_dev_count(reg: ggml_backend_reg_t) -> usize;
    pub fn ggml_backend_reg_get_proc_address(
        reg: ggml_backend_reg_t,
        name: *const c_char,
    ) -> *mut c_void;
    pub fn ggml_backend_dev_count() -> usize;
    pub fn ggml_backend_dev_get(index: usize) -> ggml_backend_dev_t;
    pub fn ggml_backend_dev_name(device: ggml_backend_dev_t) -> *const c_char;
    pub fn ggml_backend_dev_description(device: ggml_backend_dev_t) -> *const c_char;
    pub fn ggml_backend_dev_type(device: ggml_backend_dev_t) -> c_int;
    pub fn ggml_backend_dev_memory(device: ggml_backend_dev_t, free: *mut usize, total: *mut usize);
    pub fn ggml_backend_dev_by_type(type_: c_int) -> ggml_backend_dev_t;
    pub fn ggml_backend_dev_init(
        device: ggml_backend_dev_t,
        params: *const c_char,
    ) -> ggml_backend_t;
    pub fn ggml_backend_init_by_type(type_: c_int, params: *const c_char) -> ggml_backend_t;
    pub fn ggml_backend_free(backend: ggml_backend_t);
    pub fn ggml_backend_buffer_free(buffer: *mut ggml_backend_buffer);
    pub fn ggml_backend_tensor_set(
        tensor: *mut ggml_tensor,
        data: *const c_void,
        offset: usize,
        size: usize,
    );
    pub fn ggml_backend_tensor_get(
        tensor: *const ggml_tensor,
        data: *mut c_void,
        offset: usize,
        size: usize,
    );
    pub fn ggml_backend_graph_compute(backend: ggml_backend_t, cgraph: *mut ggml_cgraph) -> c_int;
    pub fn ggml_backend_graph_compute_async(
        backend: ggml_backend_t,
        cgraph: *mut ggml_cgraph,
    ) -> c_int;
    pub fn ggml_backend_synchronize(backend: ggml_backend_t);
    // -- ggml-backend.h: association / plans / copies (Phase 6) -----
    // `get_device` only asserts liveness. Plan creation asserts the
    // backend implements the plan interface — true for CPU, NULL for
    // every other backend at the pin (verified in source), so
    // `forge-core` only plans on CPU backends (`is_cpu`-gated) and
    // NULL-checks the OOM path. `tensor_copy` asserts identical
    // layout (non-public predicate: same type/ne/nb) and dereferences
    // both buffers without resolving views (NULL deref on views), so
    // `forge-core` requires same dtype+shape, contiguity, and
    // non-views on both ends.
    pub fn ggml_backend_get_device(backend: ggml_backend_t) -> ggml_backend_dev_t;
    pub fn ggml_backend_dev_backend_reg(device: ggml_backend_dev_t) -> ggml_backend_reg_t;
    pub fn ggml_backend_graph_plan_create(
        backend: ggml_backend_t,
        cgraph: *mut ggml_cgraph,
    ) -> ggml_backend_graph_plan_t;
    pub fn ggml_backend_graph_plan_free(backend: ggml_backend_t, plan: ggml_backend_graph_plan_t);
    pub fn ggml_backend_graph_plan_compute(
        backend: ggml_backend_t,
        plan: ggml_backend_graph_plan_t,
    ) -> c_int;
    pub fn ggml_backend_tensor_copy(src: *const ggml_tensor, dst: *mut ggml_tensor);
    // -- ggml-backend.h: buffer types / buffers (borrowed bufts are
    // owned by their backend or device; owned buffers free with
    // `buffer_free`; every getter below only asserts liveness) ------
    pub fn ggml_backend_get_default_buffer_type(
        backend: ggml_backend_t,
    ) -> ggml_backend_buffer_type_t;
    pub fn ggml_backend_dev_buffer_type(device: ggml_backend_dev_t) -> ggml_backend_buffer_type_t;
    pub fn ggml_backend_buft_name(buft: ggml_backend_buffer_type_t) -> *const c_char;
    pub fn ggml_backend_buft_alloc_buffer(
        buft: ggml_backend_buffer_type_t,
        size: usize,
    ) -> *mut ggml_backend_buffer;
    pub fn ggml_backend_buft_get_alignment(buft: ggml_backend_buffer_type_t) -> usize;
    pub fn ggml_backend_buft_get_max_size(buft: ggml_backend_buffer_type_t) -> usize;
    pub fn ggml_backend_buft_get_alloc_size(
        buft: ggml_backend_buffer_type_t,
        tensor: *const ggml_tensor,
    ) -> usize;
    pub fn ggml_backend_buft_is_host(buft: ggml_backend_buffer_type_t) -> bool;
    pub fn ggml_backend_cpu_buffer_type() -> ggml_backend_buffer_type_t;
    pub fn ggml_backend_buffer_name(buffer: *mut ggml_backend_buffer) -> *const c_char;
    pub fn ggml_backend_buffer_get_base(buffer: *mut ggml_backend_buffer) -> *mut c_void;
    pub fn ggml_backend_buffer_set_usage(buffer: *mut ggml_backend_buffer, usage: c_int);
    pub fn ggml_backend_buffer_get_size(buffer: *mut ggml_backend_buffer) -> usize;
    pub fn ggml_backend_buffer_get_alignment(buffer: *mut ggml_backend_buffer) -> usize;
    pub fn ggml_backend_buffer_get_max_size(buffer: *mut ggml_backend_buffer) -> usize;
    pub fn ggml_backend_buffer_is_host(buffer: *mut ggml_backend_buffer) -> bool;
    // -- ggml-backend.h: device properties / op support -------------
    // `get_props` memsets then fills (device_id NULL when unknown).
    // `supports_op` reads op/src metadata only (verified for CPU;
    // `forge-core` passes fully allocated probes regardless).
    pub fn ggml_backend_dev_get_props(
        device: ggml_backend_dev_t,
        props: *mut ggml_backend_dev_props,
    );
    pub fn ggml_backend_dev_supports_op(device: ggml_backend_dev_t, op: *const ggml_tensor)
        -> bool;

    // -- ggml-alloc.h: static graph/tensor allocation ------------------------
    pub fn ggml_backend_alloc_ctx_tensors(
        ctx: *mut ggml_context,
        backend: ggml_backend_t,
    ) -> *mut ggml_backend_buffer;
    // Allocates every tensor in `ctx` from one buffer of type
    // `buft` (NULL on failure; NULL "all allocated" when `ctx`
    // holds only views, which `forge-core` never passes here).
    pub fn ggml_backend_alloc_ctx_tensors_from_buft(
        ctx: *mut ggml_context,
        buft: ggml_backend_buffer_type_t,
    ) -> *mut ggml_backend_buffer;
    pub fn ggml_backend_tensor_alloc(
        buffer: *mut ggml_backend_buffer,
        tensor: *mut ggml_tensor,
        addr: *mut c_void,
    ) -> c_int;

    // -- ggml-cpu.h: CPU backend controls ------------------------------------
    pub fn ggml_backend_cpu_init() -> ggml_backend_t;
    pub fn ggml_backend_cpu_set_n_threads(backend_cpu: ggml_backend_t, n_threads: c_int);
    // NULL-safe guid comparison; total.
    pub fn ggml_backend_is_cpu(backend: ggml_backend_t) -> bool;
    // Fills every element of `tensor` with `value`. Aborts for
    // quantized dtypes (only I8/I16/I32/F16/BF16/F32 are
    // implemented); debug-asserts packed dim 0 and reads row strides
    // that are only correct for contiguous higher dims, so
    // `forge-core` requires F32 + contiguity and a live allocation.
    pub fn ggml_set_f32(tensor: *mut ggml_tensor, value: f32) -> *mut ggml_tensor;

    // -- llama.h: model loading / metadata ----------------------------------
    pub fn llama_model_default_params() -> llama_model_params;
    pub fn llama_model_load_from_file(
        path_model: *const c_char,
        params: llama_model_params,
    ) -> *mut llama_model;
    pub fn llama_model_free(model: *mut llama_model);
    pub fn llama_model_residency_contract_version() -> u32;
    pub fn llama_model_instance_id(model: *const llama_model) -> u64;
    pub fn llama_model_lifetime_state(
        model: *const llama_model,
        out: *mut llama_model_lifetime_state,
    ) -> c_int;
    pub fn llama_model_release_pages(model: *mut llama_model) -> c_int;
    pub fn llama_model_tensor_mapping_count(model: *const llama_model) -> c_int;
    pub fn llama_model_tensor_mapping(
        model: *const llama_model,
        index: i32,
        out: *mut llama_tensor_mapping,
    ) -> c_int;
    pub fn llama_model_release_tensor_pages(
        model: *mut llama_model,
        indices: *const i32,
        n_indices: usize,
        out: *mut llama_model_page_release_result,
    ) -> c_int;
    pub fn llama_model_prefetch_tensor_pages(
        model: *mut llama_model,
        indices: *const i32,
        n_indices: usize,
        out_requested_bytes: *mut u64,
    ) -> c_int;
    pub fn llama_model_sample_tensor_pages(
        model: *const llama_model,
        name: *const c_char,
        expected_generation: u64,
        max_pages: u64,
        out: *mut llama_page_sample_result,
    ) -> c_int;
    pub fn llama_model_sample_mapping_pages(
        model: *const llama_model,
        mapping_id: u64,
        expected_generation: u64,
        page_start: u64,
        page_end: u64,
        max_pages: u64,
        out: *mut llama_page_sample_result,
    ) -> c_int;
    pub fn llama_tensor_op_name(tensor: *const ggml_tensor) -> *const c_char;
    pub fn llama_tensor_src_count(tensor: *const ggml_tensor) -> c_int;
    pub fn llama_tensor_src_name(tensor: *const ggml_tensor, index: i32) -> *const c_char;
    pub fn llama_tensor_src_id(tensor: *const ggml_tensor, index: i32) -> u64;
    pub fn llama_model_expert_contract_version() -> u32;
    pub fn llama_model_expert_info(
        model: *const llama_model,
        out: *mut llama_model_expert_info,
    ) -> c_int;
    pub fn llama_model_expert_tensor_count(model: *const llama_model) -> c_int;
    pub fn llama_model_expert_tensor_desc(
        model: *const llama_model,
        index: i32,
        out: *mut llama_model_tensor_expert_desc,
    ) -> c_int;
    pub fn llama_model_expert_binding_count(model: *const llama_model) -> c_int;
    pub fn llama_model_expert_binding_info(
        model: *const llama_model,
        index: i32,
        out: *mut llama_expert_binding_info,
    ) -> c_int;
    pub fn llama_model_expert_binding_query(
        model: *const llama_model,
        tensor_name: *const c_char,
        expert: i32,
        out: *mut llama_expert_binding_info,
    ) -> c_int;
    pub fn llama_context_set_expert_demand_observer(
        ctx: *mut llama_context,
        observer: *const llama_expert_demand_observer,
    ) -> c_int;
    pub fn llama_context_expert_lifecycle_state(
        ctx: *const llama_context,
        out: *mut llama_context_expert_lifecycle_state,
    ) -> c_int;
    pub fn llama_context_bind_expert_slices(
        ctx: *mut llama_context,
        bindings: *const llama_expert_slice_binding,
        n_bindings: usize,
        expected_generation: u64,
        out: *mut llama_expert_bind_result,
    ) -> c_int;
    pub fn llama_context_unbind_expert_slices(
        ctx: *mut llama_context,
        refs: *const llama_expert_slice_ref,
        n_refs: usize,
        expected_generation: u64,
        out: *mut llama_expert_bind_result,
    ) -> c_int;
    pub fn llama_context_unbind_all_experts(
        ctx: *mut llama_context,
        expected_generation: u64,
        out: *mut llama_expert_bind_result,
    ) -> c_int;
    pub fn llama_streaming_contract_version() -> u32;
    pub fn llama_context_stream_register_resource(
        ctx: *mut llama_context,
        desc: *const llama_stream_resource_desc,
    ) -> i32;
    pub fn llama_context_stream_unregister_resource(
        ctx: *mut llama_context,
        reference: *const llama_stream_resource_ref,
        expected_binding_generation: u64,
        out: *mut llama_stream_bind_result,
    ) -> i32;
    pub fn llama_context_stream_bind_resource(
        ctx: *mut llama_context,
        reference: *const llama_stream_resource_ref,
        expected_binding_generation: u64,
        out: *mut llama_stream_bind_result,
    ) -> i32;
    pub fn llama_context_stream_unbind_resource(
        ctx: *mut llama_context,
        reference: *const llama_stream_resource_ref,
        expected_binding_generation: u64,
        out: *mut llama_stream_bind_result,
    ) -> i32;
    pub fn llama_context_stream_bind_expert_group(
        ctx: *mut llama_context,
        tensor_name: *const c_char,
        refs: *const llama_stream_resource_ref,
        n_refs: usize,
        expected_binding_generation: u64,
        out: *mut llama_stream_bind_result,
    ) -> i32;
    pub fn llama_context_stream_unbind_expert_group(
        ctx: *mut llama_context,
        tensor_name: *const c_char,
        refs: *const llama_stream_resource_ref,
        n_refs: usize,
        expected_binding_generation: u64,
        out: *mut llama_stream_bind_result,
    ) -> i32;
    pub fn llama_context_streaming_resource_count(ctx: *const llama_context, kind: u32) -> i32;
    pub fn llama_context_streaming_resource_info(
        ctx: *const llama_context,
        kind: u32,
        index: u32,
        out: *mut llama_stream_resource_info,
    ) -> i32;
    pub fn llama_context_streaming_state(
        ctx: *const llama_context,
        out: *mut llama_streaming_state,
    ) -> i32;
    pub fn llama_context_expert_fallback_state(
        ctx: *const llama_context,
        out: *mut llama_expert_fallback_state,
    ) -> i32;
    pub fn llama_context_expert_fallback_tensor_count(ctx: *const llama_context) -> i32;
    pub fn llama_context_expert_fallback_tensor_info(
        ctx: *const llama_context,
        index: i32,
        out: *mut llama_expert_fallback_tensor_info,
    ) -> i32;
    pub fn llama_paged_kv_contract_version() -> u32;
    pub fn llama_context_paged_kv_configure(ctx: *mut llama_context, block_tokens: u32) -> i32;
    pub fn llama_context_paged_kv_register_blocks(
        ctx: *mut llama_context,
        blocks: *const llama_paged_kv_block,
        n_blocks: usize,
    ) -> i32;
    pub fn llama_context_paged_kv_unregister_block(
        ctx: *mut llama_context,
        block_id: u64,
        expected_generation: u64,
    ) -> i32;
    pub fn llama_context_paged_kv_set_sequence(
        ctx: *mut llama_context,
        seq_id: c_int,
        block_ids: *const u64,
        n_blocks: usize,
        token_count: u32,
        generation: u64,
        expected_generation: u64,
    ) -> i32;
    pub fn llama_context_paged_kv_fork_sequence(
        ctx: *mut llama_context,
        seq_id_src: c_int,
        expected_source_generation: u64,
        seq_id_dst: c_int,
        generation: u64,
        expected_destination_generation: u64,
    ) -> i32;
    pub fn llama_context_paged_kv_remove_sequence(
        ctx: *mut llama_context,
        seq_id: c_int,
        expected_generation: u64,
    ) -> i32;
    pub fn llama_context_paged_kv_state(
        ctx: *const llama_context,
        out: *mut llama_paged_kv_state,
    ) -> i32;
    pub fn llama_context_paged_kv_sequence_info(
        ctx: *const llama_context,
        seq_id: c_int,
        out: *mut llama_paged_kv_sequence_info,
    ) -> i32;
    pub fn llama_model_n_params(model: *const llama_model) -> u64;
    // Device/offload capability facts (`llama.h`). All four take no
    // arguments and cannot fail: `max_devices` returns a constant
    // (16); `supports_mmap/mlock` return compile-time platform flags;
    // `supports_gpu_offload` loads the backend registry on first use
    // and reports whether a GPU/IGPU device (or RPC support) exists.
    pub fn llama_max_devices() -> usize;
    pub fn llama_supports_mmap() -> bool;
    pub fn llama_supports_mlock() -> bool;
    pub fn llama_supports_gpu_offload() -> bool;
    pub fn llama_model_get_vocab(model: *const llama_model) -> *const llama_vocab;
    pub fn llama_vocab_n_tokens(vocab: *const llama_vocab) -> i32;
    pub fn llama_log_set(log_callback: ggml_log_callback, user_data: *mut c_void);

    // -- llama.h: context / batch / decode / logits -------------------------
    pub fn llama_context_default_params() -> llama_context_params;
    pub fn llama_init_from_model(
        model: *mut llama_model,
        params: llama_context_params,
    ) -> *mut llama_context;
    pub fn llama_free(ctx: *mut llama_context);
    pub fn llama_model_tensor_get_bytes(
        model: *const llama_model,
        name: *const c_char,
        offset: u64,
        out: *mut std::ffi::c_void,
        size: usize,
    ) -> i32;
    pub fn llama_model_tensor_storage_count(model: *const llama_model) -> i32;
    pub fn llama_model_tensor_storage_entry(
        model: *const llama_model,
        index: i32,
        out: *mut llama_tensor_storage_info,
    ) -> i32;
    pub fn llama_model_memory_breakdown_count(model: *const llama_model) -> i32;
    pub fn llama_model_memory_breakdown_entry(
        model: *const llama_model,
        index: i32,
        out: *mut llama_buffer_memory_info,
    ) -> i32;
    pub fn llama_context_stage_layer_cuda(ctx: *mut llama_context, layer: i32) -> i32;
    pub fn llama_context_layer_staging_bytes(
        ctx: *const llama_context,
        layer: i32,
        out_bytes: *mut u64,
    ) -> i32;
    pub fn llama_context_staged_layer_info(
        ctx: *const llama_context,
        layer: i32,
        out: *mut llama_staged_layer_info,
    ) -> i32;
    pub fn llama_context_staged_tensor_count(ctx: *const llama_context, layer: i32) -> i32;
    pub fn llama_context_staged_tensor_info(
        ctx: *const llama_context,
        layer: i32,
        index: i32,
        out: *mut llama_staged_tensor_info,
    ) -> i32;
    pub fn llama_context_invalidate_graph(ctx: *mut llama_context) -> i32;
    pub fn llama_context_evict_layer_cuda(ctx: *mut llama_context, layer: i32) -> i32;
    pub fn llama_context_staging_state(
        ctx: *const llama_context,
        out: *mut llama_staging_state,
    ) -> i32;
    pub fn llama_context_staged_layer_count(ctx: *const llama_context) -> i32;
    pub fn llama_context_staged_layer_at(
        ctx: *const llama_context,
        index: i32,
        out: *mut llama_staged_layer_info,
    ) -> i32;
    pub fn llama_context_stage_layer_pending_cuda(ctx: *mut llama_context, layer: i32) -> i32;
    pub fn llama_context_pending_layer_info(
        ctx: *const llama_context,
        layer: i32,
        out: *mut llama_staged_layer_info,
    ) -> i32;
    pub fn llama_context_pending_tensor_count(ctx: *const llama_context, layer: i32) -> i32;
    pub fn llama_context_pending_tensor_info(
        ctx: *const llama_context,
        layer: i32,
        index: i32,
        out: *mut llama_staged_tensor_info,
    ) -> i32;
    pub fn llama_context_commit_pending_cuda(ctx: *mut llama_context) -> i32;
    pub fn llama_context_commit_pending_delta_cuda(
        ctx: *mut llama_context,
        remove_layers: *const i32,
        n_remove: usize,
    ) -> i32;
    pub fn llama_context_discard_pending_cuda(ctx: *mut llama_context) -> i32;
    pub fn llama_context_set_staging_pool_limit(ctx: *mut llama_context, bytes: u64) -> i32;
    pub fn llama_context_set_staging_standby_limit(ctx: *mut llama_context, bytes: u64) -> i32;
    pub fn llama_context_standby_layer_count(ctx: *const llama_context) -> i32;
    pub fn llama_context_standby_layer_at(
        ctx: *const llama_context,
        index: i32,
        out: *mut llama_staged_layer_info,
    ) -> i32;
    pub fn llama_context_memory_breakdown_count(ctx: *const llama_context) -> i32;
    pub fn llama_context_memory_breakdown_entry(
        ctx: *const llama_context,
        index: i32,
        out: *mut llama_buffer_memory_info,
    ) -> i32;
    pub fn llama_context_lifetime_state(
        ctx: *const llama_context,
        out: *mut llama_context_lifetime_state,
    ) -> c_int;
    pub fn llama_context_set_node_dispatch_observer(
        ctx: *mut llama_context,
        callback: llama_node_dispatch_callback,
        user_data: *mut c_void,
    ) -> c_int;
    pub fn llama_decode(ctx: *mut llama_context, batch: llama_batch) -> c_int;
    pub fn llama_get_logits_ith(ctx: *mut llama_context, i: c_int) -> *mut f32;
    // Actual context sizing (`llama.h`): upstream resolves/pads the
    // requested values at init (e.g. `n_ctx` pads up to a multiple of
    // 256), so `forge-core` queries these after `open` instead of
    // trusting the request. Pure getters off a live context.
    pub fn llama_n_ctx(ctx: *const llama_context) -> u32;
    pub fn llama_n_ctx_seq(ctx: *const llama_context) -> u32;
    pub fn llama_n_batch(ctx: *const llama_context) -> u32;
    pub fn llama_n_ubatch(ctx: *const llama_context) -> u32;
    pub fn llama_n_seq_max(ctx: *const llama_context) -> u32;
    // Resolved pooling type (`llama.h`): `UNSPECIFIED` becomes the
    // model default (or `NONE`) at init. Pure getter off a live
    // context; `forge-core` maps it back to `PoolingType`.
    pub fn llama_pooling_type(ctx: *const llama_context) -> c_int;
    // Post-open controls (`llama.h`): plain field updates, infallible.
    // Thread counts are consumed verbatim at compute time (0/negative
    // have no defined meaning), so `forge-core` validates `>= 1`.
    pub fn llama_set_n_threads(ctx: *mut llama_context, n_threads: c_int, n_threads_batch: c_int);
    pub fn llama_set_causal_attn(ctx: *mut llama_context, causal_attn: bool);
    // Wait for in-flight work and fold evaluation stats (`llama.h`).
    // Safe to call any time, including before any decode.
    pub fn llama_synchronize(ctx: *mut llama_context);
    pub fn llama_context_cuda_record_event(ctx: *mut llama_context, event_handle: u64) -> i32;
    pub fn llama_context_cuda_stream_wait_event(ctx: *mut llama_context, event_handle: u64) -> i32;
    // Embedding output rows (`llama.h`): same failure contract as
    // `llama_get_logits_ith` (NULL for invalid ids in release builds).
    // `_ith` rows hold `n_embd_out` floats; `_seq` rows hold
    // `n_embd_out` floats, or `n_cls_out` under RANK pooling, and are
    // NULL when pooling is NONE or the sequence has no pooled output.
    pub fn llama_get_embeddings_ith(ctx: *mut llama_context, i: c_int) -> *mut f32;
    pub fn llama_get_embeddings_seq(ctx: *mut llama_context, seq_id: c_int) -> *mut f32;
    // Context memory object (`llama.h`): borrowed handle, NULL when
    // the model has no memory (BERT-family encoders). Pure getter.
    pub fn llama_get_memory(ctx: *const llama_context) -> llama_memory_t;
    // Maximum parallel sequence id space (`llama-cparams.h`): returns
    // `LLAMA_MAX_SEQ` (256), the seq-id bound for unified-KV caches.
    pub fn llama_max_parallel_sequences() -> usize;
    // Memory sequence ops (`llama.h`): the C wrappers null-check the
    // handle but hold NO try/catch, and the implementations assert on
    // out-of-range sequence ids (unconditional abort — verified by
    // probe), on partial cross-stream copies, and on shifts for
    // multi-position (MROPE/IMROPE) models; `seq_div` with `d == 0`
    // divides by zero (verified SIGFPE). `forge-core` validates every
    // precondition. `seq_rm` alone reports failure (`false`) instead
    // of aborting. `seq_pos_min/max` return -1 for empty sequences.
    pub fn llama_memory_clear(mem: llama_memory_t, data: bool);
    pub fn llama_memory_seq_rm(mem: llama_memory_t, seq_id: c_int, p0: c_int, p1: c_int) -> bool;
    pub fn llama_memory_seq_cp(
        mem: llama_memory_t,
        seq_id_src: c_int,
        seq_id_dst: c_int,
        p0: c_int,
        p1: c_int,
    );
    pub fn llama_memory_seq_keep(mem: llama_memory_t, seq_id: c_int);
    pub fn llama_memory_seq_add(
        mem: llama_memory_t,
        seq_id: c_int,
        p0: c_int,
        p1: c_int,
        delta: c_int,
    );
    pub fn llama_memory_seq_div(mem: llama_memory_t, seq_id: c_int, p0: c_int, p1: c_int, d: c_int);
    pub fn llama_memory_seq_pos_min(mem: llama_memory_t, seq_id: c_int) -> c_int;
    pub fn llama_memory_seq_pos_max(mem: llama_memory_t, seq_id: c_int) -> c_int;
    pub fn llama_memory_can_shift(mem: llama_memory_t) -> bool;
    // Whole/sequence state serialization (`llama.h`): byte-oriented
    // only (`forge-core` binds no file or `_ext` variants). The
    // implementations catch `std::exception` internally and return 0
    // on any failure (small destination, truncated/corrupt input,
    // architecture or dtype mismatch), so 0 always means failure and
    // the reported byte count always means success. `get_data` writes
    // at most `size` bytes (overrun throws internally, never
    // overflows); `set_data` reads at most `size` bytes. Both
    // synchronize first. State holds the model-arch tag plus live KV
    // cells — no logits, no embeddings (verified by probe).
    pub fn llama_state_get_size(ctx: *mut llama_context) -> usize;
    pub fn llama_state_get_data(ctx: *mut llama_context, dst: *mut u8, size: usize) -> usize;
    pub fn llama_state_set_data(ctx: *mut llama_context, src: *const u8, size: usize) -> usize;
    pub fn llama_state_seq_get_size(ctx: *mut llama_context, seq_id: c_int) -> usize;
    pub fn llama_state_seq_get_data(
        ctx: *mut llama_context,
        dst: *mut u8,
        size: usize,
        seq_id: c_int,
    ) -> usize;
    pub fn llama_state_seq_set_data(
        ctx: *mut llama_context,
        src: *const u8,
        size: usize,
        seq_id: c_int,
    ) -> usize;

    // -- llama.h: model metadata --------------------------------------------
    pub fn llama_model_desc(model: *const llama_model, buf: *mut c_char, buf_size: usize) -> c_int;
    pub fn llama_model_size(model: *const llama_model) -> u64;
    pub fn llama_model_n_ctx_train(model: *const llama_model) -> c_int;
    pub fn llama_model_n_embd(model: *const llama_model) -> c_int;
    // Embedding widths (`llama.h`): input width sizes `llama_batch.embd`
    // rows, output width sizes `llama_get_embeddings_*` rows. Pure
    // getters off a live model; non-negative in practice, checked by
    // `forge-core` like the other dimension getters.
    pub fn llama_model_n_embd_inp(model: *const llama_model) -> c_int;
    pub fn llama_model_n_embd_out(model: *const llama_model) -> c_int;
    // Classifier head width for RANK-pooled sequence embeddings.
    // `uint32_t`, infallible on a live model.
    pub fn llama_model_n_cls_out(model: *const llama_model) -> u32;
    // Whether the model has an encoder (`llama.h`). Pure predicate off
    // a live model; `forge-core` uses it to resolve the effective
    // causal-attention state (which has no direct getter).
    pub fn llama_model_has_encoder(model: *const llama_model) -> bool;
    // RoPE family (`llama.h`): pure function of the model weights.
    // `forge-core` maps it through `rope_type` to refuse position
    // shifts on MROPE/IMROPE models (upstream aborts there).
    pub fn llama_model_rope_type(model: *const llama_model) -> c_int;
    // GGUF metadata string lookup (`llama.h`): copies the value for
    // `key` into `buf` (`snprintf` semantics, returns the would-be
    // length, or -1 when the key is absent). `forge-core` reads
    // `general.architecture` once at context creation to detect
    // DeepSeek-V4/V4.1 (`deepseek4`/`deepseek41`), whose memory keeps
    // per-sequence streams even when unified (so `seq < n_seq_max`
    // binds there too), and target `hy_v4_flash`'s forced unified mode.
    pub fn llama_model_meta_val_str(
        model: *const llama_model,
        key: *const c_char,
        buf: *mut c_char,
        buf_size: usize,
    ) -> c_int;
    pub fn llama_model_n_layer(model: *const llama_model) -> c_int;
    pub fn llama_model_effective_gpu_layers(model: *const llama_model) -> c_int;
    pub fn llama_model_layer_device_type(model: *const llama_model, il: i32) -> c_int;
    pub fn llama_model_output_device_type(model: *const llama_model) -> c_int;
    pub fn llama_model_n_head(model: *const llama_model) -> c_int;
    pub fn llama_model_n_head_kv(model: *const llama_model) -> c_int;

    // -- llama.h: tokenizer / vocabulary ------------------------------------
    //
    // Every per-token getter below indexes the native id table without a
    // bounds check (`vector::at` throws across the C boundary, which
    // terminates; `is_control` uses unchecked `operator[]`, which is UB
    // out of bounds), and every getter asserts the vocab type is not
    // NONE. `forge-core` therefore validates each token id against
    // `llama_vocab_n_tokens` before every call and refuses NONE vocabs
    // at `Tokenizer` construction. The deprecated `llama_token_*` /
    // `llama_add_bos/eos_token` aliases are deliberately NOT bound.
    pub fn llama_vocab_type(vocab: *const llama_vocab) -> c_int;
    pub fn llama_vocab_get_text(vocab: *const llama_vocab, token: c_int) -> *const c_char;
    pub fn llama_vocab_get_score(vocab: *const llama_vocab, token: c_int) -> f32;
    pub fn llama_vocab_get_attr(vocab: *const llama_vocab, token: c_int) -> c_int;
    pub fn llama_vocab_is_eog(vocab: *const llama_vocab, token: c_int) -> bool;
    pub fn llama_vocab_is_control(vocab: *const llama_vocab, token: c_int) -> bool;
    pub fn llama_vocab_bos(vocab: *const llama_vocab) -> c_int;
    pub fn llama_vocab_eos(vocab: *const llama_vocab) -> c_int;
    pub fn llama_vocab_eot(vocab: *const llama_vocab) -> c_int;
    pub fn llama_vocab_sep(vocab: *const llama_vocab) -> c_int;
    pub fn llama_vocab_nl(vocab: *const llama_vocab) -> c_int;
    pub fn llama_vocab_pad(vocab: *const llama_vocab) -> c_int;
    pub fn llama_vocab_mask(vocab: *const llama_vocab) -> c_int;
    pub fn llama_vocab_get_add_bos(vocab: *const llama_vocab) -> bool;
    pub fn llama_vocab_get_add_eos(vocab: *const llama_vocab) -> bool;
    // Negative return: -(required capacity); INT32_MIN on overflow.
    pub fn llama_tokenize(
        vocab: *const llama_vocab,
        text: *const c_char,
        text_len: c_int,
        tokens: *mut c_int,
        n_tokens_max: c_int,
        add_special: bool,
        parse_special: bool,
    ) -> c_int;
    pub fn llama_detokenize(
        vocab: *const llama_vocab,
        tokens: *const c_int,
        n_tokens: c_int,
        text: *mut c_char,
        text_len_max: c_int,
        remove_special: bool,
        unparse_special: bool,
    ) -> c_int;

    // -- llama.h: sampler chains ------------------------------------------
    //
    // `forge-core` drives chains exclusively through `apply` over a
    // caller-built `llama_token_data_array` (mirroring the canonical
    // flow inside `llama_sampler_sample`); the context-bound
    // `llama_sampler_sample`, backend samplers, and every sampler
    // outside greedy/dist/top-k/top-p/min-p/temp are deliberately NOT
    // bound. Constructors only fail via C++ OOM throw (process abort,
    // like a Rust allocation failure), never via NULL.
    pub fn llama_sampler_chain_default_params() -> llama_sampler_chain_params;
    pub fn llama_sampler_chain_init(params: llama_sampler_chain_params) -> *mut llama_sampler;
    pub fn llama_sampler_chain_add(chain: *mut llama_sampler, smpl: *mut llama_sampler);
    pub fn llama_sampler_chain_n(chain: *const llama_sampler) -> c_int;
    pub fn llama_sampler_chain_remove(chain: *mut llama_sampler, i: c_int) -> *mut llama_sampler;
    pub fn llama_sampler_init_greedy() -> *mut llama_sampler;
    pub fn llama_sampler_init_dist(seed: u32) -> *mut llama_sampler;
    pub fn llama_sampler_init_top_k(k: c_int) -> *mut llama_sampler;
    pub fn llama_sampler_init_top_p(p: f32, min_keep: usize) -> *mut llama_sampler;
    pub fn llama_sampler_init_min_p(p: f32, min_keep: usize) -> *mut llama_sampler;
    pub fn llama_sampler_init_temp(t: f32) -> *mut llama_sampler;
    pub fn llama_sampler_apply(smpl: *mut llama_sampler, cur_p: *mut llama_token_data_array);
    pub fn llama_sampler_accept(smpl: *mut llama_sampler, token: c_int);
    pub fn llama_sampler_reset(smpl: *mut llama_sampler);
    pub fn llama_sampler_get_seed(smpl: *const llama_sampler) -> u32;
    pub fn llama_sampler_free(smpl: *mut llama_sampler);
}

#[cfg(test)]
mod layout_tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    // Layouts audited against pinned upstream b13531 headers with gcc on x86_64
    // Linux (see docs/PIVOT.md). These tests guard against accidental
    // edits to the #[repr(C)] structs, which are passed to C by value.
    #[test]
    fn ggml_init_params_layout() {
        assert_eq!(size_of::<ggml_init_params>(), 24);
        assert_eq!(offset_of!(ggml_init_params, mem_size), 0);
        assert_eq!(offset_of!(ggml_init_params, mem_buffer), 8);
        assert_eq!(offset_of!(ggml_init_params, no_alloc), 16);
    }

    #[test]
    fn llama_tensor_mapping_layout() {
        assert_eq!(size_of::<llama_tensor_mapping>(), 96);
        assert_eq!(offset_of!(llama_tensor_mapping, name), 0);
        assert_eq!(offset_of!(llama_tensor_mapping, file_backed), 8);
        assert_eq!(offset_of!(llama_tensor_mapping, mapping_index), 12);
        assert_eq!(offset_of!(llama_tensor_mapping, mapping_size), 16);
        assert_eq!(offset_of!(llama_tensor_mapping, offset), 24);
        assert_eq!(offset_of!(llama_tensor_mapping, size), 32);
        assert_eq!(offset_of!(llama_tensor_mapping, page_size), 40);
        assert_eq!(offset_of!(llama_tensor_mapping, page_start), 48);
        assert_eq!(offset_of!(llama_tensor_mapping, page_end), 56);
        assert_eq!(offset_of!(llama_tensor_mapping, mapping_id), 64);
        assert_eq!(offset_of!(llama_tensor_mapping, mapping_generation), 72);
        assert_eq!(offset_of!(llama_tensor_mapping, file_path), 80);
        assert_eq!(offset_of!(llama_tensor_mapping, file_size), 88);
        assert_eq!(size_of::<llama_page_sample_result>(), 160);
        assert_eq!(offset_of!(llama_page_sample_result, failed_pages), 40);
        assert_eq!(offset_of!(llama_page_sample_result, page_size), 48);
        assert_eq!(offset_of!(llama_page_sample_result, page_start), 104);
        assert_eq!(offset_of!(llama_page_sample_result, page_end), 112);
        assert_eq!(offset_of!(llama_page_sample_result, page_states), 120);
        assert_eq!(offset_of!(llama_page_sample_result, page_offsets), 128);
        assert_eq!(offset_of!(llama_page_sample_result, state_capacity), 136);
        assert_eq!(offset_of!(llama_page_sample_result, states_written), 144);
        assert_eq!(offset_of!(llama_page_sample_result, truncated), 152);
        assert_eq!(offset_of!(llama_page_sample_result, error), 156);
        assert_eq!(size_of::<llama_model_page_release_result>(), 32);
        assert_eq!(size_of::<llama_model_lifetime_state>(), 32);
        assert_eq!(offset_of!(llama_model_lifetime_state, instance_id), 0);
        assert_eq!(offset_of!(llama_model_lifetime_state, active_contexts), 8);
        assert_eq!(
            offset_of!(llama_model_lifetime_state, inflight_contexts),
            16
        );
        assert_eq!(offset_of!(llama_model_lifetime_state, quiescent), 24);
        assert_eq!(offset_of!(llama_model_lifetime_state, reserved), 28);
        assert_eq!(size_of::<llama_context_lifetime_state>(), 24);
        assert_eq!(offset_of!(llama_context_lifetime_state, context_id), 0);
        assert_eq!(
            offset_of!(llama_context_lifetime_state, execution_generation),
            8
        );
        assert_eq!(offset_of!(llama_context_lifetime_state, inflight), 16);
        assert_eq!(offset_of!(llama_context_lifetime_state, synchronized), 20);
    }

    #[test]
    fn llama_expert_boundary_layout() {
        assert_eq!(size_of::<llama_model_expert_info>(), 40);
        assert_eq!(offset_of!(llama_model_expert_info, binding_generation), 24);
        assert_eq!(size_of::<llama_model_tensor_expert_desc>(), 272);
        assert_eq!(offset_of!(llama_model_tensor_expert_desc, ne), 176);
        assert_eq!(offset_of!(llama_model_tensor_expert_desc, nb), 208);
        assert_eq!(offset_of!(llama_model_tensor_expert_desc, slice_bytes), 240);
        assert_eq!(
            offset_of!(llama_model_tensor_expert_desc, tensor_bytes),
            248
        );
        assert_eq!(size_of::<llama_expert_slice_binding>(), 32);
        assert_eq!(size_of::<llama_expert_slice_ref>(), 16);
        assert_eq!(size_of::<llama_expert_bind_result>(), 40);
        assert_eq!(size_of::<llama_expert_binding_info>(), 200);
        assert_eq!(offset_of!(llama_expert_binding_info, consume_count), 184);
        assert_eq!(size_of::<llama_expert_demand_observer>(), 32);
        assert_eq!(size_of::<llama_context_expert_lifecycle_state>(), 80);
        assert_eq!(
            offset_of!(llama_context_expert_lifecycle_state, last_window_id),
            72
        );
    }

    #[test]
    fn llama_model_params_layout() {
        assert_eq!(size_of::<llama_model_tensor_buft_override>(), 16);
        assert_eq!(offset_of!(llama_model_tensor_buft_override, pattern), 0);
        assert_eq!(offset_of!(llama_model_tensor_buft_override, buft), 8);
        assert_eq!(size_of::<llama_model_params>(), 80);
        assert_eq!(offset_of!(llama_model_params, devices), 0);
        assert_eq!(offset_of!(llama_model_params, tensor_buft_overrides), 8);
        assert_eq!(offset_of!(llama_model_params, n_gpu_layers), 16);
        assert_eq!(offset_of!(llama_model_params, split_mode), 20);
        assert_eq!(offset_of!(llama_model_params, load_mode), 24);
        assert_eq!(load_mode::MMAP_NO_PREFETCH, 5);
        assert_eq!(offset_of!(llama_model_params, lazy_mode), 28);
        assert_eq!(offset_of!(llama_model_params, main_gpu), 32);
        assert_eq!(offset_of!(llama_model_params, tensor_split), 40);
        assert_eq!(offset_of!(llama_model_params, progress_callback), 48);
        assert_eq!(
            offset_of!(llama_model_params, progress_callback_user_data),
            56
        );
        assert_eq!(offset_of!(llama_model_params, kv_overrides), 64);
        assert_eq!(offset_of!(llama_model_params, vocab_only), 72);
        assert_eq!(offset_of!(llama_model_params, check_tensors), 73);
        assert_eq!(offset_of!(llama_model_params, use_extra_bufts), 74);
        assert_eq!(offset_of!(llama_model_params, no_host), 75);
        assert_eq!(offset_of!(llama_model_params, no_alloc), 76);
        assert_eq!(offset_of!(llama_model_params, load_mtp), 77);
    }

    #[test]
    fn llama_streaming_layout() {
        assert_eq!(size_of::<llama_stream_resource_desc>(), 72);
        assert_eq!(offset_of!(llama_stream_resource_desc, resource_id), 0);
        assert_eq!(offset_of!(llama_stream_resource_desc, generation), 8);
        assert_eq!(offset_of!(llama_stream_resource_desc, byte_size), 16);
        assert_eq!(offset_of!(llama_stream_resource_desc, alignment), 24);
        assert_eq!(offset_of!(llama_stream_resource_desc, tensor_name), 32);
        assert_eq!(offset_of!(llama_stream_resource_desc, data), 40);
        assert_eq!(offset_of!(llama_stream_resource_desc, expert), 48);
        assert_eq!(offset_of!(llama_stream_resource_desc, layer), 52);
        assert_eq!(offset_of!(llama_stream_resource_desc, kind), 56);
        assert_eq!(offset_of!(llama_stream_resource_desc, access), 60);
        assert_eq!(offset_of!(llama_stream_resource_desc, reserved), 64);
        assert_eq!(size_of::<llama_stream_resource_ref>(), 24);
        assert_eq!(offset_of!(llama_stream_resource_ref, kind), 16);
        assert_eq!(size_of::<llama_stream_bind_result>(), 48);
        assert_eq!(size_of::<llama_stream_resource_info>(), 256);
        assert_eq!(offset_of!(llama_stream_resource_info, kind), 64);
        assert_eq!(offset_of!(llama_stream_resource_info, expert), 80);
        assert_eq!(offset_of!(llama_stream_resource_info, layer), 84);
        assert_eq!(offset_of!(llama_stream_resource_info, ref_count), 88);
        assert_eq!(offset_of!(llama_stream_resource_info, tensor_name), 96);
        assert_eq!(size_of::<llama_streaming_state>(), 120);
        assert_eq!(offset_of!(llama_streaming_state, context_id), 0);
        assert_eq!(offset_of!(llama_streaming_state, contract_version), 80);
        assert_eq!(
            offset_of!(llama_streaming_state, paged_active_sequences),
            116
        );
        assert_eq!(size_of::<llama_expert_fallback_state>(), 64);
        assert_eq!(
            offset_of!(llama_expert_fallback_state, fallback_consumptions),
            0
        );
        assert_eq!(
            offset_of!(llama_expert_fallback_state, total_routed_tensors),
            16
        );
        assert_eq!(
            offset_of!(llama_expert_fallback_state, contract_version),
            56
        );
        assert_eq!(size_of::<llama_expert_fallback_tensor_info>(), 208);
        assert_eq!(
            offset_of!(llama_expert_fallback_tensor_info, slice_bytes),
            0
        );
        assert_eq!(offset_of!(llama_expert_fallback_tensor_info, layer), 40);
        assert_eq!(
            offset_of!(llama_expert_fallback_tensor_info, tensor_name),
            48
        );
    }

    #[test]
    fn llama_batch_layout() {
        assert_eq!(size_of::<llama_batch>(), 56);
        assert_eq!(offset_of!(llama_batch, n_tokens), 0);
        assert_eq!(offset_of!(llama_batch, token), 8);
        assert_eq!(offset_of!(llama_batch, embd), 16);
        assert_eq!(offset_of!(llama_batch, pos), 24);
        assert_eq!(offset_of!(llama_batch, n_seq_id), 32);
        assert_eq!(offset_of!(llama_batch, seq_id), 40);
        assert_eq!(offset_of!(llama_batch, logits), 48);
    }

    #[test]
    fn llama_context_params_layout() {
        assert_eq!(size_of::<llama_context_params>(), 184);
        assert_eq!(offset_of!(llama_context_params, n_ctx), 0);
        assert_eq!(offset_of!(llama_context_params, n_batch), 4);
        assert_eq!(offset_of!(llama_context_params, n_ubatch), 8);
        assert_eq!(offset_of!(llama_context_params, n_seq_max), 12);
        assert_eq!(offset_of!(llama_context_params, n_rs_seq), 16);
        assert_eq!(offset_of!(llama_context_params, n_outputs_max), 20);
        assert_eq!(offset_of!(llama_context_params, n_outputs_max_per_seq), 24);
        assert_eq!(offset_of!(llama_context_params, n_threads), 28);
        assert_eq!(offset_of!(llama_context_params, n_threads_batch), 32);
        assert_eq!(offset_of!(llama_context_params, ctx_type), 36);
        assert_eq!(offset_of!(llama_context_params, rope_scaling_type), 40);
        assert_eq!(offset_of!(llama_context_params, pooling_type), 44);
        assert_eq!(offset_of!(llama_context_params, attention_type), 48);
        assert_eq!(offset_of!(llama_context_params, flash_attn_type), 52);
        assert_eq!(offset_of!(llama_context_params, rope_freq_base), 56);
        assert_eq!(offset_of!(llama_context_params, rope_freq_scale), 60);
        assert_eq!(offset_of!(llama_context_params, yarn_ext_factor), 64);
        assert_eq!(offset_of!(llama_context_params, yarn_attn_factor), 68);
        assert_eq!(offset_of!(llama_context_params, yarn_beta_fast), 72);
        assert_eq!(offset_of!(llama_context_params, yarn_beta_slow), 76);
        assert_eq!(offset_of!(llama_context_params, yarn_orig_ctx), 80);
        assert_eq!(offset_of!(llama_context_params, cb_eval), 88);
        assert_eq!(offset_of!(llama_context_params, cb_eval_user_data), 96);
        assert_eq!(offset_of!(llama_context_params, type_k), 104);
        assert_eq!(offset_of!(llama_context_params, type_v), 108);
        assert_eq!(offset_of!(llama_context_params, moe_cache_size), 112);
        assert_eq!(offset_of!(llama_context_params, moe_cache_cpu_share), 120);
        assert_eq!(offset_of!(llama_context_params, abort_callback), 128);
        assert_eq!(offset_of!(llama_context_params, abort_callback_data), 136);
        assert_eq!(offset_of!(llama_context_params, embeddings), 144);
        assert_eq!(offset_of!(llama_context_params, offload_kqv), 145);
        assert_eq!(offset_of!(llama_context_params, no_perf), 146);
        assert_eq!(offset_of!(llama_context_params, op_offload), 147);
        assert_eq!(offset_of!(llama_context_params, swa_full), 148);
        assert_eq!(offset_of!(llama_context_params, kv_unified), 149);
        assert_eq!(offset_of!(llama_context_params, samplers), 152);
        assert_eq!(offset_of!(llama_context_params, n_samplers), 160);
        assert_eq!(offset_of!(llama_context_params, ctx_other), 168);
        assert_eq!(offset_of!(llama_context_params, paged_kv), 176);
    }

    #[test]
    fn llama_paged_kv_layout() {
        assert_eq!(size_of::<llama_paged_kv_block>(), 56);
        assert_eq!(offset_of!(llama_paged_kv_block, id), 0);
        assert_eq!(offset_of!(llama_paged_kv_block, generation), 8);
        assert_eq!(offset_of!(llama_paged_kv_block, k), 16);
        assert_eq!(offset_of!(llama_paged_kv_block, v), 24);
        assert_eq!(offset_of!(llama_paged_kv_block, k_bytes), 32);
        assert_eq!(offset_of!(llama_paged_kv_block, v_bytes), 40);
        assert_eq!(offset_of!(llama_paged_kv_block, immutable), 48);
        assert_eq!(offset_of!(llama_paged_kv_block, reserved), 52);
        assert_eq!(size_of::<llama_paged_kv_state>(), 80);
        assert_eq!(offset_of!(llama_paged_kv_state, total_block_reads), 48);
        assert_eq!(offset_of!(llama_paged_kv_state, total_token_writes), 56);
        assert_eq!(offset_of!(llama_paged_kv_state, last_table_generation), 64);
        assert_eq!(offset_of!(llama_paged_kv_state, reserved), 72);
        assert_eq!(size_of::<llama_paged_kv_sequence_info>(), 32);
        assert_eq!(offset_of!(llama_paged_kv_sequence_info, generation), 0);
        assert_eq!(offset_of!(llama_paged_kv_sequence_info, reserved), 8);
        assert_eq!(
            offset_of!(llama_paged_kv_sequence_info, committed_tokens),
            16
        );
        assert_eq!(
            offset_of!(llama_paged_kv_sequence_info, capacity_tokens),
            20
        );
        assert_eq!(offset_of!(llama_paged_kv_sequence_info, n_blocks), 24);
        assert_eq!(offset_of!(llama_paged_kv_sequence_info, reserved2), 28);
    }

    #[test]
    fn llama_token_data_layout() {
        assert_eq!(size_of::<llama_token_data>(), 12);
        assert_eq!(offset_of!(llama_token_data, id), 0);
        assert_eq!(offset_of!(llama_token_data, logit), 4);
        assert_eq!(offset_of!(llama_token_data, p), 8);
    }

    #[test]
    fn llama_token_data_array_layout() {
        assert_eq!(size_of::<llama_token_data_array>(), 32);
        assert_eq!(offset_of!(llama_token_data_array, data), 0);
        assert_eq!(offset_of!(llama_token_data_array, size), 8);
        assert_eq!(offset_of!(llama_token_data_array, selected), 16);
        assert_eq!(offset_of!(llama_token_data_array, sorted), 24);
    }

    #[test]
    fn llama_sampler_chain_params_layout() {
        assert_eq!(size_of::<llama_sampler_chain_params>(), 1);
        assert_eq!(offset_of!(llama_sampler_chain_params, no_perf), 0);
    }

    #[test]
    fn ggml_backend_dev_caps_layout() {
        assert_eq!(size_of::<ggml_backend_dev_caps>(), 6);
        assert_eq!(offset_of!(ggml_backend_dev_caps, r#async), 0);
        assert_eq!(offset_of!(ggml_backend_dev_caps, host_buffer), 1);
        assert_eq!(offset_of!(ggml_backend_dev_caps, buffer_from_host_ptr), 2);
        assert_eq!(offset_of!(ggml_backend_dev_caps, events), 3);
        assert_eq!(offset_of!(ggml_backend_dev_caps, mmap_support), 4);
        assert_eq!(offset_of!(ggml_backend_dev_caps, fast_async_host_input), 5);
    }

    #[test]
    fn ggml_backend_dev_props_layout() {
        assert_eq!(size_of::<ggml_backend_dev_props>(), 56);
        assert_eq!(offset_of!(ggml_backend_dev_props, name), 0);
        assert_eq!(offset_of!(ggml_backend_dev_props, description), 8);
        assert_eq!(offset_of!(ggml_backend_dev_props, memory_free), 16);
        assert_eq!(offset_of!(ggml_backend_dev_props, memory_total), 24);
        assert_eq!(offset_of!(ggml_backend_dev_props, type_), 32);
        assert_eq!(offset_of!(ggml_backend_dev_props, device_id), 40);
        assert_eq!(offset_of!(ggml_backend_dev_props, caps), 48);
    }
}
