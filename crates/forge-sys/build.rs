//! Link `forge-sys` against the prebuilt upstream llama.cpp/ggml shared libraries.
//!
//! The native tree is built outside the workspace by `scripts/setup-native.sh`
//! (see `docs/NATIVE.md`). Its location is `$FORGE_LLAMA_DIR` (default
//! `/var/tmp/forge-native`); this script only points the linker at it and
//! records an rpath so test binaries and downstream crates find the `.so`
//! files at runtime. Nothing is compiled or downloaded here.

use std::env;
use std::fs;
use std::path::PathBuf;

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

    let header = PathBuf::from(&root)
        .join("src")
        .join("include")
        .join("llama.h");
    if header.exists() {
        let text = fs::read_to_string(&header)
            .unwrap_or_else(|error| panic!("forge-sys: cannot read {}: {error}", header.display()));
        if !text.contains("LLAMA_LOAD_MODE_MMAP_NO_PREFETCH")
            || !text.contains("llama_model_residency_contract_version")
            || !text.contains("llama_model_lifetime_state")
            || !text.contains("llama_context_lifetime_state")
            || !text.contains("llama_model_release_pages")
            || !text.contains("llama_model_tensor_mapping_count")
            || !text.contains("llama_model_release_tensor_pages")
            || !text.contains("llama_model_prefetch_tensor_pages")
            || !text.contains("llama_tensor_src_count")
            || !text.contains("llama_tensor_src_id")
            || !text.contains("llama_context_set_node_dispatch_observer")
            || !text.contains("llama_model_sample_tensor_pages")
            || !text.contains("llama_model_sample_mapping_pages")
            || !text.contains("llama_model_effective_gpu_layers")
            || !text.contains("llama_model_layer_device_type")
            || !text.contains("llama_model_output_device_type")
            || !text.contains("llama_model_tensor_get_bytes")
            || !text.contains("llama_model_tensor_storage_count")
            || !text.contains("llama_model_tensor_storage_entry")
            || !text.contains("llama_model_memory_breakdown_count")
            || !text.contains("llama_context_stage_layer_cuda")
            || !text.contains("llama_context_layer_staging_bytes")
            || !text.contains("llama_context_staged_layer_info")
            || !text.contains("llama_context_invalidate_graph")
            || !text.contains("llama_context_evict_layer_cuda")
            || !text.contains("llama_context_staging_state")
            || !text.contains("llama_context_stage_layer_pending_cuda")
            || !text.contains("llama_context_commit_pending_cuda")
            || !text.contains("llama_context_commit_pending_delta_cuda")
            || !text.contains("llama_context_set_staging_standby_limit")
            || !text.contains("llama_context_memory_breakdown_count")
            || !text.contains("llama_context_memory_breakdown_entry")
            || !text.contains("llama_model_expert_contract_version")
            || !text.contains("llama_model_expert_info")
            || !text.contains("llama_model_expert_tensor_count")
            || !text.contains("llama_model_expert_tensor_desc")
            || !text.contains("llama_model_expert_binding_count")
            || !text.contains("llama_model_expert_binding_info")
            || !text.contains("llama_model_expert_binding_query")
            || !text.contains("llama_context_set_expert_demand_observer")
            || !text.contains("llama_context_expert_lifecycle_state")
            || !text.contains("llama_context_bind_expert_slices")
            || !text.contains("llama_context_unbind_expert_slices")
            || !text.contains("llama_context_unbind_all_experts")
        {
            panic!(
                "forge-sys: {} lacks the required native residency patch. Re-run `sh scripts/setup-native.sh` to apply patches/llama-model-residency.patch.",
                header.display()
            );
        }
        println!("cargo:rerun-if-changed={}", header.display());
    }

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    for lib in ["ggml", "ggml-base", "ggml-cpu", "llama"] {
        println!("cargo:rustc-link-lib={lib}");
    }
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    println!("cargo:rerun-if-env-changed=FORGE_LLAMA_DIR");
    println!("cargo:rerun-if-env-changed=FORGE_LLAMA_BUILD_DIR");
}
