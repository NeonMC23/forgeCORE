//! Reproducible microbenchmark for R11.7 native external paged-KV execution.
//!
//! Usage:
//!   cargo run --quiet -p forge-core --example paged_kv_native_bench --locked
//!
//! Outputs one JSON object to stdout. The benchmark profiles native decode with
//! external paged blocks vs the ordinary contiguous native KV path, block-table
//! reconfiguration, and reports parity/access counters on the deterministic
//! tiny-llama fixture. It makes no throughput claim beyond the measured run.

use forge_core::model::set_log_quiet;
use forge_core::{
    BatchBuilder, Context, ContextOptions, DType, FlashAttnType, Model, ModelOptions,
    PagedKvBlockId, PagedKvExecutionBlock, PagedKvFormat, PagedKvLayout,
};
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn fixture() -> PathBuf {
    if let Some(path) = std::env::var_os("FORGE_PAGED_KV_MODEL") {
        let path = PathBuf::from(path);
        assert!(
            path.is_file(),
            "FORGE_PAGED_KV_MODEL not found: {}",
            path.display()
        );
        return path;
    }
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("gguf")
        .join("tiny-llama.gguf")
}

fn cpu_model() -> String {
    let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") else {
        return "unknown".to_string();
    };
    for line in text.lines() {
        if let Some(value) = line.strip_prefix("model name") {
            if let Some((_, value)) = value.split_once(':') {
                return value.trim().to_string();
            }
        }
    }
    "unknown".to_string()
}

fn escape_json(value: &str) -> String {
    value.replace('\\', "\\\\").replace('"', "\\\"")
}

struct Metric {
    iterations: usize,
    total_ns: u64,
    avg_ns: f64,
    min_ns: u64,
    max_ns: u64,
    p50_ns: u64,
    p95_ns: u64,
}

fn summarize(mut samples: Vec<u64>) -> Metric {
    assert!(!samples.is_empty());
    samples.sort_unstable();
    let len = samples.len();
    let total_ns: u64 = samples.iter().sum();
    let p50_ns = samples[len / 2];
    let p95_ns = samples[((len * 95) / 100).min(len - 1)];
    Metric {
        iterations: len,
        total_ns,
        avg_ns: total_ns as f64 / len as f64,
        min_ns: samples[0],
        max_ns: samples[len - 1],
        p50_ns,
        p95_ns,
    }
}

fn metric_json(metric: &Metric) -> String {
    format!(
        "{{\"iterations\":{},\"total_ns\":{},\"avg_ns\":{:.2},\"min_ns\":{},\"max_ns\":{},\"p50_ns\":{},\"p95_ns\":{}}}",
        metric.iterations,
        metric.total_ns,
        metric.avg_ns,
        metric.min_ns,
        metric.max_ns,
        metric.p50_ns,
        metric.p95_ns
    )
}

fn context_options(paged: bool, flash: FlashAttnType, dtype: DType) -> ContextOptions {
    let mut options = ContextOptions::default();
    options.n_ctx = 256;
    options.n_threads = 1;
    options.n_batch = 16;
    options.n_ubatch = 16;
    options.n_seq_max = 1;
    options.flash_attn = flash;
    options.type_k = dtype;
    options.type_v = dtype;
    options.paged_kv = paged;
    options
}

fn decode_batch(
    context: &mut Context,
    vocab: u32,
    tokens: &[u32],
    start_position: u32,
) -> Vec<f32> {
    let mut builder = BatchBuilder::new(vocab);
    for (index, &token) in tokens.iter().enumerate() {
        builder
            .push(
                token,
                start_position + index as u32,
                index + 1 == tokens.len(),
            )
            .expect("push token");
    }
    context
        .decode(&builder.build().expect("batch"))
        .expect("decode");
    let logits = context
        .logits((tokens.len() - 1) as u32)
        .expect("logits")
        .values()
        .to_vec();
    context.synchronize();
    logits
}

fn max_abs_diff(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

fn main() {
    set_log_quiet(true);
    let path = fixture();
    let mut model_options = ModelOptions::default().without_cpu_weight_repacking();
    model_options.load_mode = forge_core::ModelLoadMode::MmapNoPrefetch;
    let model = Model::load_with_options(&path, &model_options).expect("load model");
    let vocab = model.vocab_size().expect("vocab");
    let n_layer = model.n_layer().expect("layers");
    let n_kv_head = model.n_head_kv().expect("kv heads");
    let n_head = model.n_head().expect("heads");
    let head_dim = model.n_embd().expect("n_embd") / n_head;
    let block_tokens = 4u32;
    let format = PagedKvFormat::F16;
    let layout = PagedKvLayout::new(format, n_layer, n_kv_head, head_dim, head_dim, block_tokens)
        .expect("layout");
    let prompt = [1u32, 5, 6, 7, 8];
    let n_blocks = 96usize;
    let ids: Vec<PagedKvBlockId> = (0..n_blocks)
        .map(|index| PagedKvBlockId::new(1000 + index as u64))
        .collect();

    // Deterministic parity on prompt + next token.
    let mut contiguous_parity = Context::open(
        &model,
        &context_options(false, FlashAttnType::Disabled, DType::F16),
    )
    .expect("contiguous context");
    let base_prompt = decode_batch(&mut contiguous_parity, vocab, &prompt, 0);
    let base_next = decode_batch(&mut contiguous_parity, vocab, &[9], prompt.len() as u32);
    let mut paged_parity = Context::open(
        &model,
        &context_options(true, FlashAttnType::Disabled, DType::F16),
    )
    .expect("paged context");
    paged_parity.paged_kv_configure(&layout).expect("configure");
    let blocks: Vec<PagedKvExecutionBlock> = ids
        .iter()
        .map(|id| PagedKvExecutionBlock::zeroed(*id, 7, false, &layout).unwrap())
        .collect();
    paged_parity
        .paged_kv_register_blocks(blocks)
        .expect("register");
    paged_parity
        .paged_kv_set_sequence(0, 1, 0, &ids, 0)
        .expect("set sequence");
    let paged_prompt = decode_batch(&mut paged_parity, vocab, &prompt, 0);
    let paged_next = decode_batch(&mut paged_parity, vocab, &[9], prompt.len() as u32);
    let parity_prompt_diff = max_abs_diff(&base_prompt, &paged_prompt);
    let parity_next_diff = max_abs_diff(&base_next, &paged_next);
    let counters = paged_parity.paged_kv_execution_state().expect("state");

    // Decode-next benchmark (200 incremental tokens) on fresh contexts.
    let iterations = 200usize;
    let mut contiguous = Context::open(
        &model,
        &context_options(false, FlashAttnType::Disabled, DType::F16),
    )
    .expect("contiguous context");
    decode_batch(&mut contiguous, vocab, &prompt, 0);
    let mut contiguous_samples = Vec::with_capacity(iterations);
    for step in 0..iterations {
        let token = 3 + (step % 20) as u32;
        let mut builder = BatchBuilder::new(vocab);
        builder
            .push(token, (prompt.len() + step) as u32, true)
            .unwrap();
        let batch = builder.build().unwrap();
        let start = Instant::now();
        contiguous.decode(&batch).expect("contiguous decode");
        contiguous.synchronize();
        contiguous_samples.push(start.elapsed().as_nanos() as u64);
    }

    let mut paged = Context::open(
        &model,
        &context_options(true, FlashAttnType::Disabled, DType::F16),
    )
    .expect("paged context");
    paged.paged_kv_configure(&layout).expect("configure");
    let blocks: Vec<PagedKvExecutionBlock> = ids
        .iter()
        .map(|id| PagedKvExecutionBlock::zeroed(*id, 7, false, &layout).unwrap())
        .collect();
    paged.paged_kv_register_blocks(blocks).expect("register");
    paged
        .paged_kv_set_sequence(0, 1, 0, &ids, 0)
        .expect("set sequence");
    decode_batch(&mut paged, vocab, &prompt, 0);
    let mut paged_samples = Vec::with_capacity(iterations);
    for step in 0..iterations {
        let token = 3 + (step % 20) as u32;
        let mut builder = BatchBuilder::new(vocab);
        builder
            .push(token, (prompt.len() + step) as u32, true)
            .unwrap();
        let batch = builder.build().unwrap();
        let start = Instant::now();
        paged.decode(&batch).expect("paged decode");
        paged.synchronize();
        paged_samples.push(start.elapsed().as_nanos() as u64);
    }

    // Block-table update benchmark (rebind same blocks with a new generation).
    let committed = paged.paged_kv_sequence_info(0).unwrap().committed_tokens;
    let generation = paged.paged_kv_sequence_info(0).unwrap().generation;
    let mut update_samples = Vec::with_capacity(1000);
    let mut generation = generation;
    for _ in 0..1000 {
        generation += 1;
        let start = Instant::now();
        let info = paged
            .paged_kv_set_sequence(0, generation, generation - 1, &ids, committed)
            .expect("update sequence");
        update_samples.push(start.elapsed().as_nanos() as u64);
        black_box(info);
    }
    paged.synchronize();
    let final_state = paged.paged_kv_execution_state().expect("state");

    let contiguous_metric = summarize(contiguous_samples);
    let paged_metric = summarize(paged_samples);
    let update_metric = summarize(update_samples);
    let model_path = path
        .to_string_lossy()
        .replace('\\', "\\\\")
        .replace('"', "\\\"");
    let json = format!(
        "{{\"schema_version\":1,\"benchmark\":\"paged_kv_native_execution\",\"hardware\":{{\"cpu\":\"{}\"}},\"backend\":\"CPU\",\"model\":{{\"path\":\"{}\",\"n_layer\":{},\"n_head\":{},\"n_kv_head\":{},\"head_dim\":{}}},\"layout\":{{\"format\":\"{}\",\"block_tokens\":{},\"registered_blocks\":{},\"block_bytes_k\":{},\"block_bytes_v\":{}}},\"native_attention_external_blocks\":true,\"parity\":{{\"format\":\"F16\",\"flash_attention\":false,\"prompt_max_abs_diff\":{:.9},\"next_max_abs_diff\":{:.9},\"total_block_reads\":{},\"total_token_writes\":{},\"native_attention_paged\":{}}},\"operations\":{{\"contiguous_decode_next\":{},\"paged_decode_next\":{},\"paged_set_sequence_update\":{}}},\"notes\":[\"paged_decode_next includes direct external-block K/V store and direct paged attention over the bound block table; no contiguous-cache copy/repack occurs during decode.\",\"paged_set_sequence_update rebinds the same registered blocks with an incrementing expected generation and no decode.\",\"Tiny fixture timings are correctness-oriented microbenchmarks, not throughput claims for larger models.\"]}}\n",
        escape_json(&cpu_model()),
        model_path,
        n_layer,
        n_head,
        n_kv_head,
        head_dim,
        format.name(),
        block_tokens,
        n_blocks,
        layout.block_bytes_k(),
        layout.block_bytes_v(),
        parity_prompt_diff,
        parity_next_diff,
        counters.total_block_reads,
        counters.total_token_writes,
        u32::from(counters.native_attention_paged),
        metric_json(&contiguous_metric),
        metric_json(&paged_metric),
        metric_json(&update_metric),
    );
    let _ = final_state;
    println!("{json}");
}
