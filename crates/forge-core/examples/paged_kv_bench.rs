//! Reproducible microbenchmark for the R11.6 explicit paged-KV copy bridge.
//!
//! Usage:
//!   cargo run --quiet -p forge-core --example paged_kv_bench --locked
//!
//! Outputs one JSON object to stdout. The benchmark measures only operations
//! implemented at this pin: descriptor/table lookup and validation, explicit
//! native sequence-state export/import to caller-owned host paged blocks, and
//! native decode after a contiguous setup versus a copy-bridge restore. Native
//! attention still consumes its internal contiguous KV cache; no native
//! PagedAttention or inference-throughput improvement is claimed.

use forge_core::model::set_log_quiet;
use forge_core::{
    BatchBuilder, Context, ContextOptions, DType, FlashAttnType, Model, ModelOptions,
    PagedKvBlockId, PagedKvBlockMut, PagedKvBlockRef, PagedKvBlockTable, PagedKvError,
    PagedKvFormat, PagedKvLayout,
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

fn context_options() -> ContextOptions {
    let mut options = ContextOptions::default();
    options.n_ctx = 64;
    options.n_threads = 1;
    options.n_batch = 16;
    options.n_ubatch = 16;
    options.n_seq_max = 1;
    options.flash_attn = FlashAttnType::Enabled;
    options.type_k = DType::F16;
    options.type_v = DType::F16;
    options
}

fn decode_last_logits(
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
    context
        .logits((tokens.len() - 1) as u32)
        .expect("logits")
        .values()
        .to_vec()
}

struct BenchBlock {
    id: PagedKvBlockId,
    generation: u64,
    immutable: bool,
    k: Vec<u8>,
    v: Vec<u8>,
}

struct Blocks {
    entries: Vec<BenchBlock>,
}

impl Blocks {
    fn new(ids: &[u64], generation: u64, layout: &PagedKvLayout) -> Self {
        Self {
            entries: ids
                .iter()
                .map(|&raw| BenchBlock {
                    id: PagedKvBlockId::new(raw),
                    generation,
                    immutable: false,
                    k: vec![0u8; layout.block_bytes_k()],
                    v: vec![0u8; layout.block_bytes_v()],
                })
                .collect(),
        }
    }

    fn views_mut(&mut self) -> Vec<PagedKvBlockMut<'_>> {
        self.entries
            .iter_mut()
            .map(|block| PagedKvBlockMut {
                id: block.id,
                generation: block.generation,
                immutable: block.immutable,
                k: &mut block.k,
                v: &mut block.v,
            })
            .collect()
    }

    fn views_ref(&self) -> Vec<PagedKvBlockRef<'_>> {
        self.entries
            .iter()
            .map(|block| PagedKvBlockRef {
                id: block.id,
                generation: block.generation,
                immutable: block.immutable,
                k: &block.k,
                v: &block.v,
            })
            .collect()
    }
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
    let format = PagedKvFormat::F16;
    let block_tokens = 2u32;
    let layout = PagedKvLayout::new(format, n_layer, n_kv_head, head_dim, head_dim, block_tokens)
        .expect("layout");
    let prompt = [1u32, 5, 6, 7, 8];
    let next_token = 9u32;

    let mut source = Context::open(&model, &context_options()).expect("source context");
    decode_last_logits(&mut source, vocab, &prompt, 0);
    let source_id = source.lifetime_state().unwrap().context_id;
    let block_count = (prompt.len() as u32).div_ceil(block_tokens);
    let ids: Vec<u64> = (0..block_count).map(|index| 100 + index as u64).collect();
    let id_types: Vec<PagedKvBlockId> = ids.iter().map(|&raw| PagedKvBlockId::new(raw)).collect();
    let table = PagedKvBlockTable::new(
        source_id,
        0,
        9,
        block_tokens,
        prompt.len() as u32,
        &id_types,
    )
    .expect("table");
    let mut blocks = Blocks::new(&ids, 9, &layout);

    // Block-table lookup.
    let lookup_iterations = 200_000usize;
    let start = Instant::now();
    let mut checksum = 0u64;
    for index in 0..lookup_iterations {
        let position = (index % prompt.len()) as u32;
        let (block, slot) = table.token_slot(position).expect("mapped position");
        checksum ^= block.get().wrapping_add(slot as u64);
    }
    let lookup_total = start.elapsed().as_nanos() as u64;
    black_box(checksum);

    // Block-table construction.
    let table_iterations = 20_000usize;
    let mut table_samples = Vec::with_capacity(table_iterations);
    for _ in 0..table_iterations {
        let start = Instant::now();
        let built = PagedKvBlockTable::new(
            source_id,
            0,
            9,
            block_tokens,
            prompt.len() as u32,
            &id_types,
        )
        .expect("table construction");
        table_samples.push(start.elapsed().as_nanos() as u64);
        black_box(&built);
    }

    // Native export -> caller-owned paged blocks.
    let export_iterations = 500usize;
    let mut export_samples = Vec::with_capacity(export_iterations);
    for _ in 0..export_iterations {
        let mut views = blocks.views_mut();
        let start = Instant::now();
        let report = source
            .export_paged_kv(0, &layout, &table, &mut views)
            .expect("export");
        export_samples.push(start.elapsed().as_nanos() as u64);
        black_box(report.token_count);
    }

    // Validation rejection paths (stale generation and COW immutable block).
    let reject_iterations = 2_000usize;
    let mut stale_samples = Vec::with_capacity(reject_iterations);
    let mut stale_blocks = Blocks::new(&ids, 8, &layout);
    for _ in 0..reject_iterations {
        let mut views = stale_blocks.views_mut();
        let start = Instant::now();
        let error = source
            .export_paged_kv(0, &layout, &table, &mut views)
            .expect_err("stale generation must reject");
        stale_samples.push(start.elapsed().as_nanos() as u64);
        assert!(matches!(error, PagedKvError::StaleGeneration { .. }));
    }
    let mut cow_samples = Vec::with_capacity(reject_iterations);
    for block in &mut blocks.entries {
        block.immutable = true;
    }
    for _ in 0..reject_iterations {
        let mut views = blocks.views_mut();
        let start = Instant::now();
        let error = source
            .export_paged_kv(0, &layout, &table, &mut views)
            .expect_err("immutable block must reject");
        cow_samples.push(start.elapsed().as_nanos() as u64);
        assert!(matches!(error, PagedKvError::CopyOnWriteRequired(_)));
    }
    for block in &mut blocks.entries {
        block.immutable = false;
    }
    // Restore the canonical exported block contents before import measurements.
    {
        let mut views = blocks.views_mut();
        source
            .export_paged_kv(0, &layout, &table, &mut views)
            .expect("re-export after validation checks");
    }

    // Native import into an empty sequence per iteration.
    let import_iterations = 400usize;
    let mut destination = Context::open(&model, &context_options()).expect("destination");
    let destination_id = destination.lifetime_state().unwrap().context_id;
    let destination_table = PagedKvBlockTable::new(
        destination_id,
        0,
        9,
        block_tokens,
        prompt.len() as u32,
        &id_types,
    )
    .expect("destination table");
    let mut import_samples = Vec::with_capacity(import_iterations);
    for _ in 0..import_iterations {
        let refs = blocks.views_ref();
        let start = Instant::now();
        let report = destination
            .import_paged_kv(0, &layout, &destination_table, &refs)
            .expect("import");
        import_samples.push(start.elapsed().as_nanos() as u64);
        black_box(report.token_count);
        let mut memory = destination.memory().expect("memory");
        memory.clear(true);
    }

    // Native observation.
    let observe_iterations = 50_000usize;
    let mut observe_samples = Vec::with_capacity(observe_iterations);
    for _ in 0..observe_iterations {
        let start = Instant::now();
        let observation = source.observe_paged_kv(0).expect("observe");
        observe_samples.push(start.elapsed().as_nanos() as u64);
        black_box(observation.committed_tokens);
    }

    // One-token native decode after contiguous setup versus bridge restore.
    let decode_iterations = 200usize;
    let mut contiguous_samples = Vec::with_capacity(decode_iterations);
    let mut paged_samples = Vec::with_capacity(decode_iterations);
    for _ in 0..decode_iterations {
        {
            let mut memory = source.memory().expect("memory");
            memory.clear(true);
        }
        decode_last_logits(&mut source, vocab, &prompt, 0);
        let start = Instant::now();
        let logits = decode_last_logits(&mut source, vocab, &[next_token], prompt.len() as u32);
        contiguous_samples.push(start.elapsed().as_nanos() as u64);
        black_box(logits);

        let refs = blocks.views_ref();
        destination
            .import_paged_kv(0, &layout, &destination_table, &refs)
            .expect("restore before decode benchmark");
        let start = Instant::now();
        let logits =
            decode_last_logits(&mut destination, vocab, &[next_token], prompt.len() as u32);
        paged_samples.push(start.elapsed().as_nanos() as u64);
        black_box(logits);
        let mut memory = destination.memory().expect("memory");
        memory.clear(true);
    }

    let lookup_json = format!(
        "{{\"iterations\":{},\"total_ns\":{},\"avg_ns\":{:.2}}}",
        lookup_iterations,
        lookup_total,
        lookup_total as f64 / lookup_iterations as f64
    );
    let table_metric = summarize(table_samples);
    let export_metric = summarize(export_samples);
    let import_metric = summarize(import_samples);
    let stale_metric = summarize(stale_samples);
    let cow_metric = summarize(cow_samples);
    let observe_metric = summarize(observe_samples);
    let contiguous_metric = summarize(contiguous_samples);
    let paged_metric = summarize(paged_samples);

    println!(
        "{{\"schema_version\":1,\"benchmark\":\"paged_kv_copy_bridge\",\"hardware\":{{\"cpu\":\"{}\"}},\"backend\":\"CPU\",\"model\":{{\"path\":\"{}\",\"n_layer\":{},\"n_kv_head\":{},\"head_dim\":{}}},\"layout\":{{\"format\":\"{}\",\"block_tokens\":{},\"prompt_tokens\":{},\"blocks\":{},\"block_bytes_k\":{},\"block_bytes_v\":{}}},\"native_attention_external_blocks\":false,\"operations\":{{\"block_table_lookup\":{},\"block_table_construct\":{},\"export_paged_kv\":{},\"import_paged_kv\":{},\"observe_paged_kv\":{},\"reject_stale_generation\":{},\"reject_cow_immutable\":{},\"contiguous_native_decode_next\":{},\"paged_restored_native_decode_next\":{}}},\"notes\":[\"Initialize/copy benchmarks include native sequence-state serialization through public llama_state_seq_* APIs and explicit host copy/repack; this is not native PagedAttention.\",\"decode_next timings compare native attention after contiguous setup versus after explicit copy-bridge restore; native attention itself remains contiguous in both cases and no throughput improvement is claimed.\",\"block_table_lookup is reported as total_ns/iterations; it is a pure host-side descriptor lookup without sequence-state copy.\"]}}",
        escape_json(&cpu_model()),
        escape_json(&path.to_string_lossy()),
        n_layer,
        n_kv_head,
        head_dim,
        format.name(),
        block_tokens,
        prompt.len(),
        block_count,
        layout.block_bytes_k(),
        layout.block_bytes_v(),
        lookup_json,
        metric_json(&table_metric),
        metric_json(&export_metric),
        metric_json(&import_metric),
        metric_json(&observe_metric),
        metric_json(&stale_metric),
        metric_json(&cow_metric),
        metric_json(&contiguous_metric),
        metric_json(&paged_metric)
    );
}
