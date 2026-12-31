//! Opt-in real GGUF artifact validation through public forgeCORE surfaces.
//!
//! These tests make no assumptions about a specific model name or
//! architecture beyond the documented paged-KV eligibility scope:
//!
//! ```text
//! FORGE_REAL_GGUF_MODEL=/path/to/artifact.gguf \
//!   cargo test -p forge-core --test real_model_artifacts --offline --locked \
//!     -- --ignored --nocapture --test-threads=1
//! ```
//!
//! `inspect_real_gguf_artifact` validates the full descriptor table without
//! touching tensor payloads. `bounded_cpu_real_model_load_and_decode` loads
//! the artifact in mmap-no-prefetch mode without CPU weight repacking and
//! performs one token decode at a bounded context size.
//! `paged_kv_context_rejects_out_of_scope_artifact` checks the fail-closed
//! native paged-KV gate for an artifact outside the documented
//! llama/qwen2/qwen2moe/gptneox scope.

mod support;

use forge_core::model::set_log_quiet;
use forge_core::{
    inspect_gguf_path, BatchBuilder, Context, ContextOptions, DType, DeviceType, FlashAttnType,
    GpuLayers, Model, ModelLoadMode, ModelOptions, SplitMode,
};
use std::collections::BTreeMap;
use std::path::PathBuf;

fn model_path() -> PathBuf {
    support::external_fixture_path("FORGE_REAL_GGUF_MODEL", "real GGUF artifact validation")
}

#[test]
#[ignore = "requires FORGE_REAL_GGUF_MODEL=<local GGUF artifact>"]
fn inspect_real_gguf_artifact() {
    let path = model_path();
    let inspection = inspect_gguf_path(&path).expect("inspect real GGUF artifact");
    assert!(matches!(inspection.version, 2 | 3));
    assert!(!inspection.tensors.is_empty());
    let architecture = inspection
        .metadata_value("general.architecture")
        .and_then(|value| value.as_str())
        .unwrap_or("<absent>");
    let mut dtype_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for tensor in &inspection.tensors {
        let geometry = tensor
            .storage_geometry()
            .expect("checked descriptor storage geometry");
        let values_per_block = geometry.values_per_block as u64;
        let bytes_per_block = geometry.bytes_per_block as u64;
        assert_eq!(tensor.element_count % values_per_block, 0);
        assert_eq!(
            tensor.byte_length,
            (tensor.element_count / values_per_block) * bytes_per_block
        );
        assert!(
            tensor.quant_format().is_ok() || tensor.dtype == DType::MXFP4,
            "checkpoint tensor lacks QuantFormat mapping outside documented MXFP4 geometry exception"
        );
        let end = tensor.end_offset().expect("checked tensor end");
        assert!(end <= inspection.file_size, "tensor exceeds file size");
        assert!(
            tensor.file_offset >= inspection.data_start,
            "tensor starts before data section"
        );
        *dtype_counts.entry(tensor.dtype.name()).or_insert(0) += 1;
    }
    println!(
        "real_model_artifacts inspect: version={} bytes={} tensors={} metadata={} architecture={} data_start={} dtypes={:?}",
        inspection.version,
        inspection.file_size,
        inspection.tensors.len(),
        inspection.metadata.len(),
        architecture,
        inspection.data_start,
        dtype_counts,
    );
}

#[test]
#[ignore = "requires FORGE_REAL_GGUF_MODEL=<local GGUF artifact>; CPU-only bounded decode"]
fn bounded_cpu_real_model_load_and_decode() {
    set_log_quiet(true);
    let path = model_path();
    let mut model_options = ModelOptions::default().without_cpu_weight_repacking();
    model_options.load_mode = ModelLoadMode::MmapNoPrefetch;
    let model = Model::load_with_options(&path, &model_options).expect("load real GGUF model");
    let vocab = model.vocab_size().expect("vocab size");
    assert!(vocab > 1);
    let layers = model.n_layer().expect("layer count");
    let mut context_options = ContextOptions::default();
    context_options.n_ctx = 64;
    context_options.n_threads = 2;
    context_options.n_threads_batch = 2;
    context_options.n_batch = 1;
    context_options.n_ubatch = 1;
    context_options.n_seq_max = 1;
    context_options.flash_attn = FlashAttnType::Disabled;
    let mut context = Context::open(&model, &context_options).expect("open real model context");
    let mut builder = BatchBuilder::new(vocab);
    builder.push(1, 0, true).expect("push bounded token");
    context
        .decode(&builder.build().expect("bounded batch"))
        .expect("decode bounded token");
    let logits = context.logits(0).expect("read logits").values().to_vec();
    assert_eq!(logits.len(), vocab as usize);
    assert!(logits.iter().all(|value| value.is_finite()));
    let (argmax, max) =
        logits
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |best, (index, &value)| {
                if value > best.1 {
                    (index, value)
                } else {
                    best
                }
            });
    println!(
        "real_model_artifacts bounded decode: layers={} vocab={} n_ctx={} state_size={:?} finite=true argmax={} max={:.6}",
        layers,
        vocab,
        context.n_ctx(),
        context.state_size(),
        argmax,
        max,
    );
}

#[test]
#[ignore = "requires FORGE_REAL_GGUF_MODEL=<local GGUF artifact> and a CUDA-enabled native build/GPU"]
fn bounded_cuda_offload_real_model_decode() {
    set_log_quiet(true);
    let path = model_path();
    let gpu_layers = match std::env::var("FORGE_REAL_GGUF_GPU_LAYERS").ok().as_deref() {
        None | Some("1") => GpuLayers::Count(1),
        Some("all") | Some("-1") => GpuLayers::All,
        Some(value) => GpuLayers::Count(value.parse().expect("FORGE_REAL_GGUF_GPU_LAYERS count")),
    };
    let gpu = forge_core::enumerate_devices()
        .into_iter()
        .find(|device| matches!(device.device_type, DeviceType::Gpu))
        .expect("CUDA GPU device");
    let mut model_options = ModelOptions::default().without_cpu_weight_repacking();
    model_options.load_mode = ModelLoadMode::MmapNoPrefetch;
    model_options.gpu_layers = gpu_layers;
    model_options.split_mode = SplitMode::None;
    model_options.devices = Some(vec![gpu]);
    let model =
        Model::load_with_options(&path, &model_options).expect("load real GGUF model on CUDA");
    let effective_layers = model.effective_gpu_layers().expect("effective gpu layers");
    assert!(
        effective_layers > 0,
        "CUDA offload did not place model layers"
    );
    let vocab = model.vocab_size().expect("vocab size");
    let mut context_options = ContextOptions::default();
    context_options.n_ctx = 64;
    context_options.n_threads = 2;
    context_options.n_threads_batch = 2;
    context_options.n_batch = 1;
    context_options.n_ubatch = 1;
    context_options.n_seq_max = 1;
    let mut context = Context::open(&model, &context_options).expect("open CUDA model context");
    let mut builder = BatchBuilder::new(vocab);
    builder.push(1, 0, true).expect("push bounded token");
    context
        .decode(&builder.build().expect("bounded batch"))
        .expect("decode bounded token");
    let logits = context.logits(0).expect("read logits").values().to_vec();
    assert_eq!(logits.len(), vocab as usize);
    assert!(logits.iter().all(|value| value.is_finite()));
    let (argmax, max) =
        logits
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |best, (index, &value)| {
                if value > best.1 {
                    (index, value)
                } else {
                    best
                }
            });
    println!(
        "real_model_artifacts bounded CUDA decode: effective_gpu_layers={} n_ctx={} finite=true argmax={} max={:.6}",
        effective_layers,
        context.n_ctx(),
        argmax,
        max,
    );
    println!("model_memory_breakdown={:?}", model.memory_breakdown());
}

#[test]
#[ignore = "requires FORGE_REAL_GGUF_MODEL=<an artifact outside llama/qwen2/qwen2moe/gptneox paged-KV scope>"]
fn paged_kv_context_rejects_out_of_scope_artifact() {
    set_log_quiet(true);
    let path = model_path();
    let inspection = inspect_gguf_path(&path).expect("inspect real GGUF artifact");
    let architecture = inspection
        .metadata_value("general.architecture")
        .and_then(|value| value.as_str())
        .unwrap_or("<absent>");
    assert!(
        !matches!(architecture, "llama" | "qwen2" | "qwen2moe" | "gptneox"),
        "artifact architecture {architecture} is inside the documented paged-KV scope"
    );
    let mut model_options = ModelOptions::default().without_cpu_weight_repacking();
    model_options.load_mode = ModelLoadMode::MmapNoPrefetch;
    let model = Model::load_with_options(&path, &model_options).expect("load real GGUF model");
    let mut context_options = ContextOptions::default();
    context_options.n_ctx = 64;
    context_options.n_threads = 2;
    context_options.n_threads_batch = 2;
    context_options.n_batch = 1;
    context_options.n_ubatch = 1;
    context_options.n_seq_max = 1;
    context_options.paged_kv = true;
    let error = Context::open(&model, &context_options)
        .expect_err("out-of-scope artifact must not enter paged-KV execution");
    println!("real_model_artifacts paged gate: architecture={architecture} error={error}");
}
