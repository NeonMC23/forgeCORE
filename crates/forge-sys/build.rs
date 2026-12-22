//! Link `forge-sys` against the prebuilt pinned llama.cpp/ggml shared libraries.
//!
//! The native tree is built outside the workspace by `scripts/setup-native.sh`
//! (see `docs/NATIVE.md`). This script:
//! 1. requires the pinned headers and shared libraries to exist;
//! 2. verifies every bound `llama_*`/`ggml_*` function is declared in the
//!    corresponding patched native headers;
//! 3. compiles a tiny C probe against those headers and generates Rust layout
//!    and enum-constant assertions so `#[repr(C)]` drift fails the build.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

struct FieldSpec {
    rust: &'static str,
    c: &'static str,
}

struct StructSpec {
    name: &'static str,
    fields: &'static [FieldSpec],
}

macro_rules! fields {
    ($($rust:literal => $c:literal),* $(,)?) => {
        &[$(FieldSpec { rust: $rust, c: $c }),*]
    };
}

const STRUCTS: &[StructSpec] = &[
    StructSpec {
        name: "ggml_init_params",
        fields: fields!(
            "mem_size" => "mem_size",
            "mem_buffer" => "mem_buffer",
            "no_alloc" => "no_alloc",
        ),
    },
    StructSpec {
        name: "ggml_backend_dev_caps",
        fields: fields!(
            "r#async" => "async",
            "host_buffer" => "host_buffer",
            "buffer_from_host_ptr" => "buffer_from_host_ptr",
            "events" => "events",
            "mmap_support" => "mmap_support",
            "fast_async_host_input" => "fast_async_host_input",
        ),
    },
    StructSpec {
        name: "ggml_backend_dev_props",
        fields: fields!(
            "name" => "name",
            "description" => "description",
            "memory_free" => "memory_free",
            "memory_total" => "memory_total",
            "type_" => "type",
            "device_id" => "device_id",
            "caps" => "caps",
        ),
    },
    StructSpec {
        name: "llama_buffer_memory_info",
        fields: fields!(
            "buffer_type" => "buffer_type",
            "device_name" => "device_name",
            "model_bytes" => "model_bytes",
            "context_bytes" => "context_bytes",
            "compute_bytes" => "compute_bytes",
        ),
    },
    StructSpec {
        name: "llama_tensor_storage_info",
        fields: fields!(
            "name" => "name",
            "buffer_type" => "buffer_type",
            "device_name" => "device_name",
            "type_name" => "type_name",
            "layer" => "layer",
            "buffer_index" => "buffer_index",
            "is_host" => "is_host",
            "file_backed" => "file_backed",
            "tensor_bytes" => "tensor_bytes",
            "tensor_offset" => "tensor_offset",
            "buffer_bytes" => "buffer_bytes",
        ),
    },
    StructSpec {
        name: "llama_staged_tensor_info",
        fields: fields!(
            "name" => "name",
            "device_ptr" => "device_ptr",
            "bytes" => "bytes",
            "layer" => "layer",
        ),
    },
    StructSpec {
        name: "llama_staging_state",
        fields: fields!(
            "graph_phase" => "graph_phase",
            "graph_invalidated" => "graph_invalidated",
            "resident_layers" => "resident_layers",
            "pending_layers" => "pending_layers",
            "resident_bytes" => "resident_bytes",
            "pending_bytes" => "pending_bytes",
            "pool_bytes" => "pool_bytes",
            "pool_limit_bytes" => "pool_limit_bytes",
            "pool_buffers" => "pool_buffers",
            "commit_count" => "commit_count",
            "standby_bytes" => "standby_bytes",
            "standby_limit_bytes" => "standby_limit_bytes",
            "standby_layers" => "standby_layers",
            "standby_hits" => "standby_hits",
            "allocation_count" => "allocation_count",
            "release_count" => "release_count",
            "reuse_count" => "reuse_count",
            "staging_failures" => "staging_failures",
            "graph_invalidation_count" => "graph_invalidation_count",
            "graph_rebuild_count" => "graph_rebuild_count",
            "scheduler_reset_count" => "scheduler_reset_count",
            "graph_build_ns" => "graph_build_ns",
            "last_graph_build_ns" => "last_graph_build_ns",
            "invalidation_failures" => "invalidation_failures",
            "quiescence_wait_ns" => "quiescence_wait_ns",
            "last_quiescence_wait_ns" => "last_quiescence_wait_ns",
            "eviction_supported" => "eviction_supported",
            "allocation_reuse_supported" => "allocation_reuse_supported",
            "transfer_compute_overlap_supported" => "transfer_compute_overlap_supported",
            "reserved2" => "reserved2",
        ),
    },
    StructSpec {
        name: "llama_staged_layer_info",
        fields: fields!(
            "layer" => "layer",
            "tensor_count" => "tensor_count",
            "device_bytes" => "device_bytes",
            "graph_substitutions" => "graph_substitutions",
            "promoted_from_standby" => "promoted_from_standby",
            "reserved" => "reserved",
        ),
    },
    StructSpec {
        name: "llama_model_expert_info",
        fields: fields!(
            "is_moe" => "is_moe",
            "n_expert" => "n_expert",
            "n_expert_used" => "n_expert_used",
            "n_layer" => "n_layer",
            "routed_tensor_count" => "routed_tensor_count",
            "shared_tensor_count" => "shared_tensor_count",
            "binding_generation" => "binding_generation",
            "observer_contract_version" => "observer_contract_version",
            "reserved" => "reserved",
        ),
    },
    StructSpec {
        name: "llama_model_tensor_expert_desc",
        fields: fields!(
            "name" => "name",
            "layer" => "layer",
            "kind" => "kind",
            "tensor_type" => "tensor_type",
            "n_expert" => "n_expert",
            "ne" => "ne",
            "nb" => "nb",
            "slice_bytes" => "slice_bytes",
            "tensor_bytes" => "tensor_bytes",
            "host_buffer" => "host_buffer",
            "repacked" => "repacked",
            "contiguous" => "contiguous",
            "bindable" => "bindable",
        ),
    },
    StructSpec {
        name: "llama_expert_slice_binding",
        fields: fields!(
            "tensor_name" => "tensor_name",
            "expert" => "expert",
            "reserved" => "reserved",
            "data" => "data",
            "size" => "size",
        ),
    },
    StructSpec {
        name: "llama_expert_slice_ref",
        fields: fields!(
            "tensor_name" => "tensor_name",
            "expert" => "expert",
            "reserved" => "reserved",
        ),
    },
    StructSpec {
        name: "llama_expert_bind_result",
        fields: fields!(
            "binding_generation" => "binding_generation",
            "copied_bytes" => "copied_bytes",
            "released_bytes" => "released_bytes",
            "bound_count" => "bound_count",
            "replaced_count" => "replaced_count",
            "removed_count" => "removed_count",
            "reserved" => "reserved",
        ),
    },
    StructSpec {
        name: "llama_expert_binding_info",
        fields: fields!(
            "tensor_name" => "tensor_name",
            "layer" => "layer",
            "expert" => "expert",
            "bytes" => "bytes",
            "binding_generation" => "binding_generation",
            "consume_count" => "consume_count",
            "bound" => "bound",
            "effective_placement" => "effective_placement",
        ),
    },
    StructSpec {
        name: "llama_expert_demand_observer",
        fields: fields!(
            "on_demand" => "on_demand",
            "on_release" => "on_release",
            "user_data" => "user_data",
            "reserved" => "reserved",
        ),
    },
    StructSpec {
        name: "llama_context_expert_lifecycle_state",
        fields: fields!(
            "observer_installed" => "observer_installed",
            "active_windows" => "active_windows",
            "context_id" => "context_id",
            "execution_generation" => "execution_generation",
            "demand_windows" => "demand_windows",
            "completed_windows" => "completed_windows",
            "failed_windows" => "failed_windows",
            "cancelled_windows" => "cancelled_windows",
            "aborted_executions" => "aborted_executions",
            "last_layer" => "last_layer",
            "last_status" => "last_status",
            "last_window_id" => "last_window_id",
        ),
    },
    StructSpec {
        name: "llama_model_params",
        fields: fields!(
            "devices" => "devices",
            "tensor_buft_overrides" => "tensor_buft_overrides",
            "n_gpu_layers" => "n_gpu_layers",
            "split_mode" => "split_mode",
            "load_mode" => "load_mode",
            "lazy_mode" => "lazy_mode",
            "main_gpu" => "main_gpu",
            "tensor_split" => "tensor_split",
            "progress_callback" => "progress_callback",
            "progress_callback_user_data" => "progress_callback_user_data",
            "kv_overrides" => "kv_overrides",
            "vocab_only" => "vocab_only",
            "check_tensors" => "check_tensors",
            "use_extra_bufts" => "use_extra_bufts",
            "no_host" => "no_host",
            "no_alloc" => "no_alloc",
            "load_mtp" => "load_mtp",
        ),
    },
    StructSpec {
        name: "llama_tensor_mapping",
        fields: fields!(
            "name" => "name",
            "file_backed" => "file_backed",
            "mapping_index" => "mapping_index",
            "mapping_size" => "mapping_size",
            "offset" => "offset",
            "size" => "size",
            "page_size" => "page_size",
            "page_start" => "page_start",
            "page_end" => "page_end",
            "mapping_id" => "mapping_id",
            "mapping_generation" => "mapping_generation",
            "file_path" => "file_path",
            "file_size" => "file_size",
        ),
    },
    StructSpec {
        name: "llama_page_sample_result",
        fields: fields!(
            "requested_pages" => "requested_pages",
            "sampled_pages" => "sampled_pages",
            "resident_pages" => "resident_pages",
            "nonresident_pages" => "nonresident_pages",
            "unknown_pages" => "unknown_pages",
            "failed_pages" => "failed_pages",
            "page_size" => "page_size",
            "max_pages" => "max_pages",
            "mapping_id" => "mapping_id",
            "mapping_generation" => "mapping_generation",
            "mapping_size" => "mapping_size",
            "tensor_offset" => "tensor_offset",
            "tensor_size" => "tensor_size",
            "page_start" => "page_start",
            "page_end" => "page_end",
            "page_states" => "page_states",
            "page_offsets" => "page_offsets",
            "state_capacity" => "state_capacity",
            "states_written" => "states_written",
            "truncated" => "truncated",
            "error" => "error",
        ),
    },
    StructSpec {
        name: "llama_model_lifetime_state",
        fields: fields!(
            "instance_id" => "instance_id",
            "active_contexts" => "active_contexts",
            "inflight_contexts" => "inflight_contexts",
            "quiescent" => "quiescent",
            "reserved" => "reserved",
        ),
    },
    StructSpec {
        name: "llama_context_lifetime_state",
        fields: fields!(
            "context_id" => "context_id",
            "execution_generation" => "execution_generation",
            "inflight" => "inflight",
            "synchronized" => "synchronized",
        ),
    },
    StructSpec {
        name: "llama_model_page_release_result",
        fields: fields!(
            "released_bytes" => "released_bytes",
            "skipped_shared_bytes" => "skipped_shared_bytes",
            "non_file_backed_tensors" => "non_file_backed_tensors",
            "selected_tensors" => "selected_tensors",
        ),
    },
    StructSpec {
        name: "llama_stream_resource_desc",
        fields: fields!(
            "resource_id" => "resource_id",
            "generation" => "generation",
            "byte_size" => "byte_size",
            "alignment" => "alignment",
            "tensor_name" => "tensor_name",
            "data" => "data",
            "expert" => "expert",
            "layer" => "layer",
            "kind" => "kind",
            "access" => "access",
            "reserved" => "reserved",
        ),
    },
    StructSpec {
        name: "llama_stream_resource_ref",
        fields: fields!(
            "resource_id" => "resource_id",
            "generation" => "generation",
            "kind" => "kind",
            "reserved" => "reserved",
        ),
    },
    StructSpec {
        name: "llama_stream_bind_result",
        fields: fields!(
            "binding_generation" => "binding_generation",
            "bound_count" => "bound_count",
            "replaced_count" => "replaced_count",
            "removed_count" => "removed_count",
            "copied_bytes" => "copied_bytes",
            "released_bytes" => "released_bytes",
        ),
    },
    StructSpec {
        name: "llama_stream_resource_info",
        fields: fields!(
            "resource_id" => "resource_id",
            "resource_generation" => "resource_generation",
            "binding_generation" => "binding_generation",
            "byte_size" => "byte_size",
            "consume_count" => "consume_count",
            "copied_bytes" => "copied_bytes",
            "read_count" => "read_count",
            "write_count" => "write_count",
            "kind" => "kind",
            "bound" => "bound",
            "immutable" => "immutable",
            "placement" => "placement",
            "expert" => "expert",
            "layer" => "layer",
            "ref_count" => "ref_count",
            "reserved" => "reserved",
            "tensor_name" => "tensor_name",
        ),
    },
    StructSpec {
        name: "llama_streaming_state",
        fields: fields!(
            "context_id" => "context_id",
            "execution_generation" => "execution_generation",
            "model_binding_generation" => "model_binding_generation",
            "total_expert_consumptions" => "total_expert_consumptions",
            "total_dense_consumptions" => "total_dense_consumptions",
            "paged_block_reads" => "paged_block_reads",
            "paged_token_writes" => "paged_token_writes",
            "last_table_generation" => "last_table_generation",
            "total_copy_bytes" => "total_copy_bytes",
            "reserved" => "reserved",
            "contract_version" => "contract_version",
            "inflight" => "inflight",
            "synchronized" => "synchronized",
            "active_windows" => "active_windows",
            "registered_expert_resources" => "registered_expert_resources",
            "bound_expert_resources" => "bound_expert_resources",
            "registered_dense_resources" => "registered_dense_resources",
            "bound_dense_resources" => "bound_dense_resources",
            "paged_registered_blocks" => "paged_registered_blocks",
            "paged_active_sequences" => "paged_active_sequences",
        ),
    },
    StructSpec {
        name: "llama_expert_fallback_state",
        fields: fields!(
            "fallback_consumptions" => "fallback_consumptions",
            "fallback_bytes" => "fallback_bytes",
            "total_routed_tensors" => "total_routed_tensors",
            "tracked_tensors" => "tracked_tensors",
            "bound_experts" => "bound_experts",
            "total_experts" => "total_experts",
            "reserved" => "reserved",
            "contract_version" => "contract_version",
            "reserved2" => "reserved2",
        ),
    },
    StructSpec {
        name: "llama_expert_fallback_tensor_info",
        fields: fields!(
            "slice_bytes" => "slice_bytes",
            "fallback_consumptions" => "fallback_consumptions",
            "fallback_bytes" => "fallback_bytes",
            "bound_experts" => "bound_experts",
            "total_experts" => "total_experts",
            "layer" => "layer",
            "reserved" => "reserved",
            "tensor_name" => "tensor_name",
        ),
    },
    StructSpec {
        name: "llama_batch",
        fields: fields!(
            "n_tokens" => "n_tokens",
            "token" => "token",
            "embd" => "embd",
            "pos" => "pos",
            "n_seq_id" => "n_seq_id",
            "seq_id" => "seq_id",
            "logits" => "logits",
        ),
    },
    StructSpec {
        name: "llama_context_params",
        fields: fields!(
            "n_ctx" => "n_ctx",
            "n_batch" => "n_batch",
            "n_ubatch" => "n_ubatch",
            "n_seq_max" => "n_seq_max",
            "n_rs_seq" => "n_rs_seq",
            "n_outputs_max" => "n_outputs_max",
            "n_outputs_max_per_seq" => "n_outputs_max_per_seq",
            "n_threads" => "n_threads",
            "n_threads_batch" => "n_threads_batch",
            "ctx_type" => "ctx_type",
            "rope_scaling_type" => "rope_scaling_type",
            "pooling_type" => "pooling_type",
            "attention_type" => "attention_type",
            "flash_attn_type" => "flash_attn_type",
            "rope_freq_base" => "rope_freq_base",
            "rope_freq_scale" => "rope_freq_scale",
            "yarn_ext_factor" => "yarn_ext_factor",
            "yarn_attn_factor" => "yarn_attn_factor",
            "yarn_beta_fast" => "yarn_beta_fast",
            "yarn_beta_slow" => "yarn_beta_slow",
            "yarn_orig_ctx" => "yarn_orig_ctx",
            "cb_eval" => "cb_eval",
            "cb_eval_user_data" => "cb_eval_user_data",
            "type_k" => "type_k",
            "type_v" => "type_v",
            "moe_cache_size" => "moe_cache_size",
            "moe_cache_cpu_share" => "moe_cache_cpu_share",
            "abort_callback" => "abort_callback",
            "abort_callback_data" => "abort_callback_data",
            "embeddings" => "embeddings",
            "offload_kqv" => "offload_kqv",
            "no_perf" => "no_perf",
            "op_offload" => "op_offload",
            "swa_full" => "swa_full",
            "kv_unified" => "kv_unified",
            "samplers" => "samplers",
            "n_samplers" => "n_samplers",
            "ctx_other" => "ctx_other",
            "paged_kv" => "paged_kv",
        ),
    },
    StructSpec {
        name: "llama_paged_kv_block",
        fields: fields!(
            "id" => "id",
            "generation" => "generation",
            "k" => "k",
            "v" => "v",
            "k_bytes" => "k_bytes",
            "v_bytes" => "v_bytes",
            "immutable" => "immutable",
            "reserved" => "reserved",
        ),
    },
    StructSpec {
        name: "llama_paged_kv_state",
        fields: fields!(
            "contract_version" => "contract_version",
            "block_tokens" => "block_tokens",
            "n_layer" => "n_layer",
            "n_head" => "n_head",
            "n_head_kv" => "n_head_kv",
            "head_dim_k" => "head_dim_k",
            "head_dim_v" => "head_dim_v",
            "type_k" => "type_k",
            "type_v" => "type_v",
            "registered_blocks" => "registered_blocks",
            "active_sequences" => "active_sequences",
            "native_attention_paged" => "native_attention_paged",
            "total_block_reads" => "total_block_reads",
            "total_token_writes" => "total_token_writes",
            "last_table_generation" => "last_table_generation",
            "reserved" => "reserved",
        ),
    },
    StructSpec {
        name: "llama_paged_kv_sequence_info",
        fields: fields!(
            "generation" => "generation",
            "reserved" => "reserved",
            "committed_tokens" => "committed_tokens",
            "capacity_tokens" => "capacity_tokens",
            "n_blocks" => "n_blocks",
            "reserved2" => "reserved2",
        ),
    },
    StructSpec {
        name: "llama_token_data",
        fields: fields!(
            "id" => "id",
            "logit" => "logit",
            "p" => "p",
        ),
    },
    StructSpec {
        name: "llama_token_data_array",
        fields: fields!(
            "data" => "data",
            "size" => "size",
            "selected" => "selected",
            "sorted" => "sorted",
        ),
    },
    StructSpec {
        name: "llama_sampler_chain_params",
        fields: fields!("no_perf" => "no_perf"),
    },
];

/// `(generated_suffix, Rust expression, C expression)`.
const CONSTANTS: &[(&str, &str, &str)] = &[
    ("GGML_TYPE_F32", "crate::ggml_type::F32", "GGML_TYPE_F32"),
    ("GGML_TYPE_F16", "crate::ggml_type::F16", "GGML_TYPE_F16"),
    ("GGML_TYPE_Q4_0", "crate::ggml_type::Q4_0", "GGML_TYPE_Q4_0"),
    ("GGML_TYPE_Q4_1", "crate::ggml_type::Q4_1", "GGML_TYPE_Q4_1"),
    ("GGML_TYPE_Q5_0", "crate::ggml_type::Q5_0", "GGML_TYPE_Q5_0"),
    ("GGML_TYPE_Q5_1", "crate::ggml_type::Q5_1", "GGML_TYPE_Q5_1"),
    ("GGML_TYPE_Q8_0", "crate::ggml_type::Q8_0", "GGML_TYPE_Q8_0"),
    ("GGML_TYPE_Q8_1", "crate::ggml_type::Q8_1", "GGML_TYPE_Q8_1"),
    ("GGML_TYPE_Q2_K", "crate::ggml_type::Q2_K", "GGML_TYPE_Q2_K"),
    ("GGML_TYPE_Q3_K", "crate::ggml_type::Q3_K", "GGML_TYPE_Q3_K"),
    ("GGML_TYPE_Q4_K", "crate::ggml_type::Q4_K", "GGML_TYPE_Q4_K"),
    ("GGML_TYPE_Q5_K", "crate::ggml_type::Q5_K", "GGML_TYPE_Q5_K"),
    ("GGML_TYPE_Q6_K", "crate::ggml_type::Q6_K", "GGML_TYPE_Q6_K"),
    ("GGML_TYPE_Q8_K", "crate::ggml_type::Q8_K", "GGML_TYPE_Q8_K"),
    ("GGML_TYPE_I8", "crate::ggml_type::I8", "GGML_TYPE_I8"),
    ("GGML_TYPE_I16", "crate::ggml_type::I16", "GGML_TYPE_I16"),
    ("GGML_TYPE_I32", "crate::ggml_type::I32", "GGML_TYPE_I32"),
    ("GGML_TYPE_F64", "crate::ggml_type::F64", "GGML_TYPE_F64"),
    ("GGML_TYPE_BF16", "crate::ggml_type::BF16", "GGML_TYPE_BF16"),
    (
        "DEV_TYPE_CPU",
        "crate::dev_type::CPU",
        "GGML_BACKEND_DEVICE_TYPE_CPU",
    ),
    (
        "DEV_TYPE_GPU",
        "crate::dev_type::GPU",
        "GGML_BACKEND_DEVICE_TYPE_GPU",
    ),
    (
        "DEV_TYPE_IGPU",
        "crate::dev_type::IGPU",
        "GGML_BACKEND_DEVICE_TYPE_IGPU",
    ),
    (
        "DEV_TYPE_ACCEL",
        "crate::dev_type::ACCEL",
        "GGML_BACKEND_DEVICE_TYPE_ACCEL",
    ),
    (
        "DEV_TYPE_META",
        "crate::dev_type::META",
        "GGML_BACKEND_DEVICE_TYPE_META",
    ),
    (
        "STATUS_ALLOC_FAILED",
        "crate::status::ALLOC_FAILED",
        "GGML_STATUS_ALLOC_FAILED",
    ),
    (
        "STATUS_FAILED",
        "crate::status::FAILED",
        "GGML_STATUS_FAILED",
    ),
    (
        "STATUS_SUCCESS",
        "crate::status::SUCCESS",
        "GGML_STATUS_SUCCESS",
    ),
    (
        "STATUS_ABORTED",
        "crate::status::ABORTED",
        "GGML_STATUS_ABORTED",
    ),
    (
        "VOCAB_TYPE_NONE",
        "crate::vocab_type::NONE",
        "LLAMA_VOCAB_TYPE_NONE",
    ),
    (
        "VOCAB_TYPE_SPM",
        "crate::vocab_type::SPM",
        "LLAMA_VOCAB_TYPE_SPM",
    ),
    (
        "VOCAB_TYPE_BPE",
        "crate::vocab_type::BPE",
        "LLAMA_VOCAB_TYPE_BPE",
    ),
    (
        "VOCAB_TYPE_WPM",
        "crate::vocab_type::WPM",
        "LLAMA_VOCAB_TYPE_WPM",
    ),
    (
        "VOCAB_TYPE_UGM",
        "crate::vocab_type::UGM",
        "LLAMA_VOCAB_TYPE_UGM",
    ),
    (
        "VOCAB_TYPE_RWKV",
        "crate::vocab_type::RWKV",
        "LLAMA_VOCAB_TYPE_RWKV",
    ),
    (
        "VOCAB_TYPE_PLAMO2",
        "crate::vocab_type::PLAMO2",
        "LLAMA_VOCAB_TYPE_PLAMO2",
    ),
    (
        "VOCAB_TYPE_TEST",
        "crate::vocab_type::TEST",
        "LLAMA_VOCAB_TYPE_TEST",
    ),
    (
        "TOKEN_ATTR_UNDEFINED",
        "crate::token_attr::UNDEFINED",
        "LLAMA_TOKEN_ATTR_UNDEFINED",
    ),
    (
        "TOKEN_ATTR_UNKNOWN",
        "crate::token_attr::UNKNOWN",
        "LLAMA_TOKEN_ATTR_UNKNOWN",
    ),
    (
        "TOKEN_ATTR_UNUSED",
        "crate::token_attr::UNUSED",
        "LLAMA_TOKEN_ATTR_UNUSED",
    ),
    (
        "TOKEN_ATTR_NORMAL",
        "crate::token_attr::NORMAL",
        "LLAMA_TOKEN_ATTR_NORMAL",
    ),
    (
        "TOKEN_ATTR_CONTROL",
        "crate::token_attr::CONTROL",
        "LLAMA_TOKEN_ATTR_CONTROL",
    ),
    (
        "TOKEN_ATTR_USER_DEFINED",
        "crate::token_attr::USER_DEFINED",
        "LLAMA_TOKEN_ATTR_USER_DEFINED",
    ),
    (
        "TOKEN_ATTR_BYTE",
        "crate::token_attr::BYTE",
        "LLAMA_TOKEN_ATTR_BYTE",
    ),
    (
        "TOKEN_ATTR_NORMALIZED",
        "crate::token_attr::NORMALIZED",
        "LLAMA_TOKEN_ATTR_NORMALIZED",
    ),
    (
        "TOKEN_ATTR_LSTRIP",
        "crate::token_attr::LSTRIP",
        "LLAMA_TOKEN_ATTR_LSTRIP",
    ),
    (
        "TOKEN_ATTR_RSTRIP",
        "crate::token_attr::RSTRIP",
        "LLAMA_TOKEN_ATTR_RSTRIP",
    ),
    (
        "TOKEN_ATTR_SINGLE_WORD",
        "crate::token_attr::SINGLE_WORD",
        "LLAMA_TOKEN_ATTR_SINGLE_WORD",
    ),
    (
        "SPLIT_MODE_NONE",
        "crate::split_mode::NONE",
        "LLAMA_SPLIT_MODE_NONE",
    ),
    (
        "SPLIT_MODE_LAYER",
        "crate::split_mode::LAYER",
        "LLAMA_SPLIT_MODE_LAYER",
    ),
    (
        "SPLIT_MODE_ROW",
        "crate::split_mode::ROW",
        "LLAMA_SPLIT_MODE_ROW",
    ),
    (
        "SPLIT_MODE_TENSOR",
        "crate::split_mode::TENSOR",
        "LLAMA_SPLIT_MODE_TENSOR",
    ),
    (
        "LOAD_MODE_AUTO",
        "crate::load_mode::AUTO",
        "LLAMA_LOAD_MODE_AUTO",
    ),
    (
        "LOAD_MODE_NONE",
        "crate::load_mode::NONE",
        "LLAMA_LOAD_MODE_NONE",
    ),
    (
        "LOAD_MODE_MMAP",
        "crate::load_mode::MMAP",
        "LLAMA_LOAD_MODE_MMAP",
    ),
    (
        "LOAD_MODE_MLOCK",
        "crate::load_mode::MLOCK",
        "LLAMA_LOAD_MODE_MLOCK",
    ),
    (
        "LOAD_MODE_MMAP_MLOCK",
        "crate::load_mode::MMAP_MLOCK",
        "LLAMA_LOAD_MODE_MMAP_MLOCK",
    ),
    (
        "LOAD_MODE_MMAP_NO_PREFETCH",
        "crate::load_mode::MMAP_NO_PREFETCH",
        "LLAMA_LOAD_MODE_MMAP_NO_PREFETCH",
    ),
    (
        "POOLING_TYPE_UNSPECIFIED",
        "crate::pooling_type::UNSPECIFIED",
        "LLAMA_POOLING_TYPE_UNSPECIFIED",
    ),
    (
        "POOLING_TYPE_NONE",
        "crate::pooling_type::NONE",
        "LLAMA_POOLING_TYPE_NONE",
    ),
    (
        "POOLING_TYPE_MEAN",
        "crate::pooling_type::MEAN",
        "LLAMA_POOLING_TYPE_MEAN",
    ),
    (
        "POOLING_TYPE_CLS",
        "crate::pooling_type::CLS",
        "LLAMA_POOLING_TYPE_CLS",
    ),
    (
        "POOLING_TYPE_LAST",
        "crate::pooling_type::LAST",
        "LLAMA_POOLING_TYPE_LAST",
    ),
    (
        "POOLING_TYPE_RANK",
        "crate::pooling_type::RANK",
        "LLAMA_POOLING_TYPE_RANK",
    ),
    (
        "ATTENTION_TYPE_UNSPECIFIED",
        "crate::attention_type::UNSPECIFIED",
        "LLAMA_ATTENTION_TYPE_UNSPECIFIED",
    ),
    (
        "ATTENTION_TYPE_CAUSAL",
        "crate::attention_type::CAUSAL",
        "LLAMA_ATTENTION_TYPE_CAUSAL",
    ),
    (
        "ATTENTION_TYPE_NON_CAUSAL",
        "crate::attention_type::NON_CAUSAL",
        "LLAMA_ATTENTION_TYPE_NON_CAUSAL",
    ),
    (
        "FLASH_ATTN_TYPE_AUTO",
        "crate::flash_attn_type::AUTO",
        "LLAMA_FLASH_ATTN_TYPE_AUTO",
    ),
    (
        "FLASH_ATTN_TYPE_DISABLED",
        "crate::flash_attn_type::DISABLED",
        "LLAMA_FLASH_ATTN_TYPE_DISABLED",
    ),
    (
        "FLASH_ATTN_TYPE_ENABLED",
        "crate::flash_attn_type::ENABLED",
        "LLAMA_FLASH_ATTN_TYPE_ENABLED",
    ),
    (
        "ROPE_TYPE_NONE",
        "crate::rope_type::NONE",
        "LLAMA_ROPE_TYPE_NONE",
    ),
    (
        "ROPE_TYPE_NORM",
        "crate::rope_type::NORM",
        "LLAMA_ROPE_TYPE_NORM",
    ),
    (
        "ROPE_TYPE_NEOX",
        "crate::rope_type::NEOX",
        "LLAMA_ROPE_TYPE_NEOX",
    ),
    (
        "ROPE_TYPE_MROPE",
        "crate::rope_type::MROPE",
        "LLAMA_ROPE_TYPE_MROPE",
    ),
    (
        "ROPE_TYPE_VISION",
        "crate::rope_type::VISION",
        "LLAMA_ROPE_TYPE_VISION",
    ),
    (
        "ROPE_TYPE_IMROPE",
        "crate::rope_type::IMROPE",
        "LLAMA_ROPE_TYPE_IMROPE",
    ),
    ("TOKEN_NULL", "crate::LLAMA_TOKEN_NULL", "LLAMA_TOKEN_NULL"),
    (
        "DEFAULT_SEED",
        "crate::LLAMA_DEFAULT_SEED",
        "LLAMA_DEFAULT_SEED",
    ),
    (
        "EXPERT_TENSOR_OTHER",
        "crate::expert::TENSOR_OTHER",
        "LLAMA_EXPERT_TENSOR_OTHER",
    ),
    (
        "EXPERT_TENSOR_ROUTED",
        "crate::expert::TENSOR_ROUTED",
        "LLAMA_EXPERT_TENSOR_ROUTED",
    ),
    (
        "EXPERT_TENSOR_SHARED",
        "crate::expert::TENSOR_SHARED",
        "LLAMA_EXPERT_TENSOR_SHARED",
    ),
    (
        "EXPERT_PLACEMENT_MODEL_STORAGE",
        "crate::expert::PLACEMENT_MODEL_STORAGE",
        "LLAMA_EXPERT_PLACEMENT_MODEL_STORAGE",
    ),
    (
        "EXPERT_PLACEMENT_HOST_BOUND_SLAB",
        "crate::expert::PLACEMENT_HOST_BOUND_SLAB",
        "LLAMA_EXPERT_PLACEMENT_HOST_BOUND_SLAB",
    ),
    ("EXPERT_OK", "crate::expert::OK", "LLAMA_EXPERT_OK"),
    (
        "EXPERT_ERR_INVALID_ARGUMENT",
        "crate::expert::ERR_INVALID_ARGUMENT",
        "LLAMA_EXPERT_ERR_INVALID_ARGUMENT",
    ),
    (
        "EXPERT_ERR_NOT_MOE",
        "crate::expert::ERR_NOT_MOE",
        "LLAMA_EXPERT_ERR_NOT_MOE",
    ),
    (
        "EXPERT_ERR_UNKNOWN_TENSOR",
        "crate::expert::ERR_UNKNOWN_TENSOR",
        "LLAMA_EXPERT_ERR_UNKNOWN_TENSOR",
    ),
    (
        "EXPERT_ERR_NOT_ROUTED",
        "crate::expert::ERR_NOT_ROUTED",
        "LLAMA_EXPERT_ERR_NOT_ROUTED",
    ),
    (
        "EXPERT_ERR_EXPERT_RANGE",
        "crate::expert::ERR_EXPERT_RANGE",
        "LLAMA_EXPERT_ERR_EXPERT_RANGE",
    ),
    (
        "EXPERT_ERR_SIZE_MISMATCH",
        "crate::expert::ERR_SIZE_MISMATCH",
        "LLAMA_EXPERT_ERR_SIZE_MISMATCH",
    ),
    (
        "EXPERT_ERR_UNSUPPORTED_LAYOUT",
        "crate::expert::ERR_UNSUPPORTED_LAYOUT",
        "LLAMA_EXPERT_ERR_UNSUPPORTED_LAYOUT",
    ),
    (
        "EXPERT_ERR_BUSY",
        "crate::expert::ERR_BUSY",
        "LLAMA_EXPERT_ERR_BUSY",
    ),
    (
        "EXPERT_ERR_ALLOCATION",
        "crate::expert::ERR_ALLOCATION",
        "LLAMA_EXPERT_ERR_ALLOCATION",
    ),
    (
        "EXPERT_ERR_DUPLICATE",
        "crate::expert::ERR_DUPLICATE",
        "LLAMA_EXPERT_ERR_DUPLICATE",
    ),
    (
        "EXPERT_ERR_NOT_BOUND",
        "crate::expert::ERR_NOT_BOUND",
        "LLAMA_EXPERT_ERR_NOT_BOUND",
    ),
    (
        "EXPERT_ERR_CALLBACK",
        "crate::expert::ERR_CALLBACK",
        "LLAMA_EXPERT_ERR_CALLBACK",
    ),
    (
        "EXPERT_ERR_ABORTED",
        "crate::expert::ERR_ABORTED",
        "LLAMA_EXPERT_ERR_ABORTED",
    ),
    (
        "EXPERT_ERR_STALE_GENERATION",
        "crate::expert::ERR_STALE_GENERATION",
        "LLAMA_EXPERT_ERR_STALE_GENERATION",
    ),
    (
        "EXPERT_ERR_UNSUPPORTED_BACKEND",
        "crate::expert::ERR_UNSUPPORTED_BACKEND",
        "LLAMA_EXPERT_ERR_UNSUPPORTED_BACKEND",
    ),
    (
        "EXPERT_WINDOW_COMPLETED",
        "crate::expert::WINDOW_COMPLETED",
        "LLAMA_EXPERT_WINDOW_COMPLETED",
    ),
    (
        "EXPERT_WINDOW_CANCELLED",
        "crate::expert::WINDOW_CANCELLED",
        "LLAMA_EXPERT_WINDOW_CANCELLED",
    ),
    (
        "STREAM_RESOURCE_NONE",
        "crate::stream::RESOURCE_NONE",
        "LLAMA_STREAM_RESOURCE_NONE",
    ),
    (
        "STREAM_RESOURCE_EXPERT",
        "crate::stream::RESOURCE_EXPERT",
        "LLAMA_STREAM_RESOURCE_EXPERT",
    ),
    (
        "STREAM_RESOURCE_DENSE",
        "crate::stream::RESOURCE_DENSE",
        "LLAMA_STREAM_RESOURCE_DENSE",
    ),
    (
        "STREAM_RESOURCE_PAGED_KV",
        "crate::stream::RESOURCE_PAGED_KV",
        "LLAMA_STREAM_RESOURCE_PAGED_KV",
    ),
    (
        "STREAM_ACCESS_READ",
        "crate::stream::ACCESS_READ",
        "LLAMA_STREAM_ACCESS_READ",
    ),
    (
        "STREAM_ACCESS_WRITE",
        "crate::stream::ACCESS_WRITE",
        "LLAMA_STREAM_ACCESS_WRITE",
    ),
    (
        "STREAM_PLACEMENT_MODEL_STORAGE",
        "crate::stream::PLACEMENT_MODEL_STORAGE",
        "LLAMA_STREAM_PLACEMENT_MODEL_STORAGE",
    ),
    (
        "STREAM_PLACEMENT_EXTERNAL_HOST",
        "crate::stream::PLACEMENT_EXTERNAL_HOST",
        "LLAMA_STREAM_PLACEMENT_EXTERNAL_HOST",
    ),
    ("STREAM_OK", "crate::stream::OK", "LLAMA_STREAM_OK"),
    (
        "STREAM_INVALID_ARGUMENT",
        "crate::stream::INVALID_ARGUMENT",
        "LLAMA_STREAM_INVALID_ARGUMENT",
    ),
    (
        "STREAM_UNSUPPORTED",
        "crate::stream::UNSUPPORTED",
        "LLAMA_STREAM_UNSUPPORTED",
    ),
    ("STREAM_BUSY", "crate::stream::BUSY", "LLAMA_STREAM_BUSY"),
    (
        "STREAM_STALE_GENERATION",
        "crate::stream::STALE_GENERATION",
        "LLAMA_STREAM_STALE_GENERATION",
    ),
    (
        "STREAM_DUPLICATE",
        "crate::stream::DUPLICATE",
        "LLAMA_STREAM_DUPLICATE",
    ),
    (
        "STREAM_NOT_FOUND",
        "crate::stream::NOT_FOUND",
        "LLAMA_STREAM_NOT_FOUND",
    ),
    (
        "STREAM_SIZE_MISMATCH",
        "crate::stream::SIZE_MISMATCH",
        "LLAMA_STREAM_SIZE_MISMATCH",
    ),
    (
        "STREAM_UNSUPPORTED_LAYOUT",
        "crate::stream::UNSUPPORTED_LAYOUT",
        "LLAMA_STREAM_UNSUPPORTED_LAYOUT",
    ),
    (
        "STREAM_ALLOCATION_FAILED",
        "crate::stream::ALLOCATION_FAILED",
        "LLAMA_STREAM_ALLOCATION_FAILED",
    ),
    (
        "STREAM_NOT_BOUND",
        "crate::stream::NOT_BOUND",
        "LLAMA_STREAM_NOT_BOUND",
    ),
    (
        "STREAM_CONFLICT",
        "crate::stream::CONFLICT",
        "LLAMA_STREAM_CONFLICT",
    ),
];

fn panic_missing_header(path: &Path) -> ! {
    panic!(
        "forge-sys: required pinned native header not found at {}. Run `sh scripts/setup-native.sh` first (see docs/NATIVE.md).",
        path.display()
    );
}

fn verify_bound_symbols(src_lib: &Path, llama_header: &str, ggml_headers: &str) {
    let source = fs::read_to_string(src_lib)
        .unwrap_or_else(|error| panic!("forge-sys: cannot read {}: {error}", src_lib.display()));
    let mut checked_llama = 0usize;
    let mut checked_ggml = 0usize;
    for line in source.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("pub fn ") else {
            continue;
        };
        let name = rest
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .next()
            .unwrap_or("");
        if name.starts_with("llama_") {
            if !llama_header.contains(name) {
                panic!(
                    "forge-sys: bound FFI function `{name}` is not declared in the patched llama.h. Re-run `sh scripts/setup-native.sh`."
                );
            }
            checked_llama += 1;
        } else if name.starts_with("ggml_") {
            if !ggml_headers.contains(name) {
                panic!(
                    "forge-sys: bound FFI function `{name}` is not declared in the pinned ggml headers. Re-run `sh scripts/setup-native.sh`."
                );
            }
            checked_ggml += 1;
        }
    }
    if checked_llama == 0 || checked_ggml == 0 {
        panic!(
            "forge-sys: failed to discover bound FFI declarations in {} (llama={checked_llama}, ggml={checked_ggml})",
            src_lib.display()
        );
    }
}

fn rust_const(name: &str) -> String {
    name.to_ascii_uppercase()
}

fn main() {
    let root = env::var("FORGE_LLAMA_DIR").unwrap_or_else(|_| "/var/tmp/forge-native".to_string());
    let build_dir = env::var("FORGE_LLAMA_BUILD_DIR").unwrap_or_else(|_| "build".to_string());
    let lib_dir = PathBuf::from(&root).join(&build_dir).join("bin");

    for soname in ["libggml.so", "libllama.so"] {
        if !lib_dir.join(soname).exists() {
            panic!(
                "forge-sys: {soname} not found under {}. Run `sh scripts/setup-native.sh` first (see docs/NATIVE.md).",
                lib_dir.display()
            );
        }
    }

    let include_dir = PathBuf::from(&root).join("src").join("include");
    let ggml_include_dir = PathBuf::from(&root)
        .join("src")
        .join("ggml")
        .join("include");
    let llama_header_path = include_dir.join("llama.h");
    let ggml_header_path = ggml_include_dir.join("ggml.h");
    let ggml_backend_header_path = ggml_include_dir.join("ggml-backend.h");
    let ggml_cpu_header_path = ggml_include_dir.join("ggml-cpu.h");
    let ggml_alloc_header_path = ggml_include_dir.join("ggml-alloc.h");

    for path in [
        &llama_header_path,
        &ggml_header_path,
        &ggml_backend_header_path,
        &ggml_cpu_header_path,
        &ggml_alloc_header_path,
    ] {
        if !path.is_file() {
            panic_missing_header(path);
        }
    }

    let llama_header = fs::read_to_string(&llama_header_path).unwrap_or_else(|error| {
        panic!(
            "forge-sys: cannot read {}: {error}",
            llama_header_path.display()
        )
    });
    let ggml_headers = [
        &ggml_header_path,
        &ggml_backend_header_path,
        &ggml_cpu_header_path,
        &ggml_alloc_header_path,
    ]
    .iter()
    .map(|path| {
        fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("forge-sys: cannot read {}: {error}", path.display()))
    })
    .collect::<Vec<_>>()
    .join("\n");

    let src_lib = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap())
        .join("src")
        .join("lib.rs");
    verify_bound_symbols(&src_lib, &llama_header, &ggml_headers);

    // Compile a C probe against the actual headers. This is the authoritative
    // ABI oracle for every #[repr(C)] struct and bound enum constant.
    let probe_source = build_c_probe();
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let c_path = out_dir.join("forge_sys_abi_probe.c");
    let exe_path = out_dir.join("forge_sys_abi_probe");
    fs::write(&c_path, probe_source)
        .unwrap_or_else(|error| panic!("forge-sys: cannot write {}: {error}", c_path.display()));

    let compiler = env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let compile = Command::new(&compiler)
        .arg("-std=c11")
        .arg("-O0")
        .arg("-I")
        .arg(&include_dir)
        .arg("-I")
        .arg(&ggml_include_dir)
        .arg(&c_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .unwrap_or_else(|error| {
            panic!(
                "forge-sys: failed to run C compiler `{compiler}` for native ABI probe: {error}. Install a C toolchain or set CC."
            )
        });
    if !compile.status.success() {
        panic!(
            "forge-sys: native ABI probe failed to compile against pinned headers:\n{}",
            String::from_utf8_lossy(&compile.stderr)
        );
    }
    let run = Command::new(&exe_path)
        .output()
        .unwrap_or_else(|error| panic!("forge-sys: failed to run native ABI probe: {error}"));
    if !run.status.success() {
        panic!(
            "forge-sys: native ABI probe exited with {}: {}",
            run.status,
            String::from_utf8_lossy(&run.stderr)
        );
    }
    let stdout = String::from_utf8(run.stdout)
        .unwrap_or_else(|error| panic!("forge-sys: ABI probe output was not UTF-8: {error}"));
    let mut values: BTreeMap<String, String> = BTreeMap::new();
    for line in stdout.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        values.insert(key.to_string(), value.to_string());
    }

    let mut generated = String::new();
    generated.push_str("// @generated by forge-sys/build.rs from the pinned native headers.\n");
    generated.push_str(
        "// Do not edit; run `sh scripts/setup-native.sh` to regenerate from headers.\n\n",
    );

    for spec in STRUCTS {
        let prefix = spec.name.to_ascii_uppercase();
        let size_key = format!("SIZE_{}", spec.name);
        let size = values.get(&size_key).unwrap_or_else(|| {
            panic!("forge-sys: ABI probe did not report {size_key}");
        });
        generated.push_str(&format!(
            "#[allow(dead_code)]\npub(crate) const {prefix}_SIZE: usize = {size};\n"
        ));
        for field in spec.fields {
            let key = format!("OFF_{}_{}", spec.name, field.c);
            let value = values
                .get(&key)
                .unwrap_or_else(|| panic!("forge-sys: ABI probe did not report {key}"));
            generated.push_str(&format!(
                "#[allow(dead_code)]\npub(crate) const {prefix}_{}_OFF: usize = {value};\n",
                rust_const(field.c)
            ));
        }
        generated.push('\n');
    }
    for (suffix, _, _) in CONSTANTS {
        let key = format!("CONST_{suffix}");
        let value = values
            .get(&key)
            .unwrap_or_else(|| panic!("forge-sys: ABI probe did not report {key}"));
        generated.push_str(&format!(
            "#[allow(dead_code)]\npub(crate) const {suffix}: i64 = {value};\n"
        ));
    }
    generated.push_str("\nconst _: () = {\n");
    for spec in STRUCTS {
        let prefix = spec.name.to_ascii_uppercase();
        generated.push_str(&format!(
            "    assert!(::core::mem::size_of::<{}>() == {prefix}_SIZE);\n",
            spec.name
        ));
        for field in spec.fields {
            generated.push_str(&format!(
                "    assert!(::core::mem::offset_of!({}, {}) == {prefix}_{}_OFF);\n",
                spec.name,
                field.rust,
                rust_const(field.c)
            ));
        }
    }
    for (suffix, rust_expr, _) in CONSTANTS {
        generated.push_str(&format!("    assert!(({rust_expr}) as i64 == {suffix});\n"));
    }
    generated.push_str("};\n");

    let generated_path = out_dir.join("native_abi.rs");
    fs::write(&generated_path, generated).unwrap_or_else(|error| {
        panic!(
            "forge-sys: cannot write {}: {error}",
            generated_path.display()
        )
    });

    for path in [
        &llama_header_path,
        &ggml_header_path,
        &ggml_backend_header_path,
        &ggml_cpu_header_path,
        &ggml_alloc_header_path,
    ] {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    println!("cargo:rerun-if-changed={}", src_lib.display());
    println!("cargo:rerun-if-env-changed=CC");
    println!("cargo:rerun-if-env-changed=FORGE_LLAMA_DIR");
    println!("cargo:rerun-if-env-changed=FORGE_LLAMA_BUILD_DIR");
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    for lib in ["ggml", "ggml-base", "ggml-cpu", "llama"] {
        println!("cargo:rustc-link-lib={lib}");
    }
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
}

fn build_c_probe() -> String {
    let mut program = String::new();
    program.push_str("#include <stddef.h>\n#include <stdio.h>\n#include \"llama.h\"\n#include \"ggml.h\"\n#include \"ggml-backend.h\"\n#include \"ggml-alloc.h\"\n\n");
    program.push_str("int main(void) {\n");
    for spec in STRUCTS {
        program.push_str(&format!(
            "    printf(\"SIZE_{0}=%zu\\n\", sizeof(struct {0}));\n",
            spec.name
        ));
        for field in spec.fields {
            program.push_str(&format!(
                "    printf(\"OFF_{0}_{1}=%zu\\n\", offsetof(struct {0}, {1}));\n",
                spec.name, field.c
            ));
        }
    }
    for (suffix, _, c_expr) in CONSTANTS {
        program.push_str(&format!(
            "    printf(\"CONST_{suffix}=%lld\\n\", (long long)({c_expr}));\n"
        ));
    }
    program.push_str("    return 0;\n}\n");
    program
}
