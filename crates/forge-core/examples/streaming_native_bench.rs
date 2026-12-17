//! Reproducible microbenchmark for R11.8/R11.9 unified native streaming resources.
//!
//! Usage:
//!   cargo run --quiet -p forge-core --example streaming_native_bench --locked
//!
//! Outputs one machine-readable JSON object to stdout. It measures the three
//! CPU resource categories on committed deterministic fixtures plus unified
//! lifecycle and combined execution paths. Tiny-fixture timings are
//! correctness-oriented microbenchmarks, not throughput claims for large
//! models; real-model evidence lives under `docs/evidence/R11_8_STREAMING_EXECUTION/`.

use forge_core::model::set_log_quiet;
use forge_core::{
    BatchBuilder, Context, ContextOptions, DType, ExpertDemandRequest, ExpertReleaseRequest,
    ExpertTensorKind, ExpertWindowOutcome, FlashAttnType, Model, ModelLoadMode, ModelOptions,
    PagedKvBlockId, PagedKvExecutionBlock, PagedKvFormat, PagedKvLayout, StreamingExecution,
    StreamingExpertHandler, StreamingHostBuffer, StreamingResourceKind,
};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Instant;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("gguf")
        .join(name)
}

fn load_model(path: &Path) -> Model {
    set_log_quiet(true);
    let mut options = ModelOptions::default().without_cpu_weight_repacking();
    options.load_mode = ModelLoadMode::MmapNoPrefetch;
    Model::load_with_options(path, &options).expect("fixture model")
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

fn options(threads: u32) -> ContextOptions {
    let mut options = ContextOptions::default();
    options.n_ctx = 512;
    options.n_threads = threads;
    options.n_threads_batch = threads;
    options.n_batch = 16;
    options.n_ubatch = 16;
    options.n_seq_max = 1;
    options
}

fn dsv4_options() -> ContextOptions {
    let mut options = ContextOptions::default();
    options.n_ctx = 256;
    options.n_threads = 1;
    options.n_threads_batch = 1;
    options.n_batch = 32;
    options.n_ubatch = 32;
    options
}

fn decode_once(context: &mut Context, vocab: u32, tokens: &[u32], start: u32) -> Vec<f32> {
    let mut builder = BatchBuilder::new(vocab);
    for (index, &token) in tokens.iter().enumerate() {
        builder
            .push(token, start + index as u32, index + 1 == tokens.len())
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

fn read_tensor(model: &Model, name: &str) -> Vec<u8> {
    let info = model
        .tensor_storage()
        .expect("tensor storage")
        .into_iter()
        .find(|info| info.name == name)
        .unwrap_or_else(|| panic!("tensor {name}"));
    let mut bytes = vec![0u8; info.tensor_bytes as usize];
    model
        .read_tensor_bytes(name, 0, &mut bytes)
        .unwrap_or_else(|error| panic!("read {name}: {error}"));
    bytes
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

fn sample_decode_next(
    context: &mut Context,
    vocab: u32,
    start_position: u32,
    iterations: usize,
) -> Vec<u64> {
    let mut samples = Vec::with_capacity(iterations);
    for step in 0..iterations {
        let token = 3 + (step % 20) as u32;
        let mut builder = BatchBuilder::new(vocab);
        builder
            .push(token, start_position + step as u32, true)
            .unwrap();
        let batch = builder.build().unwrap();
        let begin = Instant::now();
        context.decode(&batch).expect("decode");
        context.synchronize();
        samples.push(begin.elapsed().as_nanos() as u64);
    }
    samples
}

struct DenseResult {
    parity_prompt: f32,
    parity_next: f32,
    consume_count: u64,
    copied_bytes: u64,
    metric: Metric,
    baseline_metric: Metric,
}

fn bench_dense(model: &Model) -> DenseResult {
    let vocab = model.vocab_size().unwrap();
    let tensor_name = "blk.0.attn_v.weight";
    let bytes = read_tensor(model, tensor_name);
    let iterations = 200usize;

    let mut baseline = Context::open(model, &options(1)).unwrap();
    let baseline_prompt = decode_once(&mut baseline, vocab, &[1, 5, 6], 0);
    let baseline_next = decode_once(&mut baseline, vocab, &[7], 3);
    let baseline_samples = sample_decode_next(&mut baseline, vocab, 4, iterations);
    let baseline_metric = summarize(baseline_samples);
    drop(baseline);

    let mut dense = Context::open(model, &options(1)).unwrap();
    let resource_id = 11;
    dense
        .streaming_register_dense_buffer(
            resource_id,
            1,
            tensor_name,
            StreamingHostBuffer::from_bytes(&bytes).unwrap(),
        )
        .unwrap();
    dense
        .streaming_bind_dense_buffer(resource_id, 1, 0)
        .unwrap();
    let dense_prompt = decode_once(&mut dense, vocab, &[1, 5, 6], 0);
    let dense_next = decode_once(&mut dense, vocab, &[7], 3);
    let dense_samples = sample_decode_next(&mut dense, vocab, 4, iterations);
    let dense_metric = summarize(dense_samples);
    let observation = dense
        .streaming_resources(Some(StreamingResourceKind::Dense))
        .unwrap()
        .into_iter()
        .find(|item| item.resource_id == resource_id)
        .unwrap();
    let state = dense.streaming_state().unwrap();
    assert_eq!(observation.copied_bytes, 0);
    assert_eq!(state.total_copy_bytes, 0);
    dense
        .streaming_unbind_resource(StreamingResourceKind::Dense, resource_id, 1, 0)
        .unwrap();
    dense
        .streaming_unregister_resource(StreamingResourceKind::Dense, resource_id, 1, 0)
        .unwrap();
    drop(dense);
    DenseResult {
        parity_prompt: max_abs_diff(&baseline_prompt, &dense_prompt),
        parity_next: max_abs_diff(&baseline_next, &dense_next),
        consume_count: observation.consume_count,
        copied_bytes: observation.copied_bytes,
        metric: dense_metric,
        baseline_metric,
    }
}

#[derive(Debug, Clone)]
struct ExpertRelease {
    outcome: ExpertWindowOutcome,
    resources: usize,
    consume: u64,
    copied: u64,
}

struct ExpertCore {
    model: Model,
    tensors_by_layer: BTreeMap<u32, Vec<(String, usize)>>,
    next_resource: u64,
    next_window: u64,
    pending: BTreeMap<u64, Vec<(u64, u64, String, u32)>>,
    releases: Vec<ExpertRelease>,
    windows: usize,
}

struct BenchExpertHandler {
    core: Rc<RefCell<ExpertCore>>,
}

impl StreamingExpertHandler for BenchExpertHandler {
    fn on_expert_demand(
        &mut self,
        execution: &mut StreamingExecution<'_>,
        request: &ExpertDemandRequest,
    ) -> Result<u64, String> {
        let mut core = self.core.borrow_mut();
        let names = core
            .tensors_by_layer
            .get(&request.layer)
            .cloned()
            .unwrap_or_default();
        let mut pending = Vec::new();
        for &expert in &request.unique_experts {
            for (name, slice_bytes) in &names {
                let id = core.next_resource;
                core.next_resource += 1;
                let mut buffer =
                    StreamingHostBuffer::zeroed(*slice_bytes).map_err(|e| e.to_string())?;
                core.model
                    .read_tensor_bytes(
                        name,
                        u64::from(expert) * *slice_bytes as u64,
                        buffer.as_mut_slice(),
                    )
                    .map_err(|e| e.to_string())?;
                execution
                    .register_expert_buffer(id, 1, name, expert, buffer)
                    .map_err(|e| e.to_string())?;
                execution
                    .bind_expert_resource(id, 1, 0)
                    .map_err(|e| e.to_string())?;
                pending.push((id, 1, name.clone(), expert));
            }
        }
        let window = core.next_window;
        core.next_window += 1;
        core.pending.insert(window, pending);
        Ok(window)
    }

    fn on_expert_release(
        &mut self,
        execution: &mut StreamingExecution<'_>,
        request: &ExpertReleaseRequest,
    ) -> Result<(), String> {
        let mut core = self.core.borrow_mut();
        let pending = core
            .pending
            .remove(&request.window_id)
            .ok_or_else(|| format!("unknown window {}", request.window_id))?;
        let observations = execution
            .resources(Some(StreamingResourceKind::Expert))
            .map_err(|e| e.to_string())?;
        let mut consume = 0u64;
        let mut copied = 0u64;
        for (id, _, name, expert) in &pending {
            let obs = observations
                .iter()
                .find(|item| item.resource_id == *id)
                .ok_or_else(|| format!("missing resource {id}"))?;
            if obs.tensor_name != *name || obs.expert != Some(*expert) {
                return Err(format!("resource identity mismatch {id}"));
            }
            consume += obs.consume_count;
            copied += obs.copied_bytes;
        }
        for (id, generation, _, _) in &pending {
            execution
                .unbind_resource(StreamingResourceKind::Expert, *id, *generation, 0)
                .map_err(|e| e.to_string())?;
            execution
                .unregister_resource(StreamingResourceKind::Expert, *id, *generation, 0)
                .map_err(|e| e.to_string())?;
        }
        let _ = request.layer;
        core.releases.push(ExpertRelease {
            outcome: request.outcome,
            resources: pending.len(),
            consume,
            copied,
        });
        core.windows += 1;
        Ok(())
    }
}

struct ExpertResult {
    parity_prompt: f32,
    parity_next: f32,
    windows: usize,
    resources: usize,
    total_consume: u64,
    copied_bytes: u64,
    metric: Metric,
}

fn bench_expert(model: &Model) -> (ExpertResult, Metric) {
    let vocab = model.vocab_size().unwrap();
    let iterations = 100usize;
    let mut baseline = Context::open(model, &dsv4_options()).unwrap();
    let baseline_prompt = decode_once(&mut baseline, vocab, &[1], 0);
    let baseline_next = decode_once(&mut baseline, vocab, &[2], 1);
    let baseline_samples = sample_decode_next(&mut baseline, vocab, 2, iterations);
    let baseline_metric = summarize(baseline_samples);
    drop(baseline);

    let mut tensors_by_layer: BTreeMap<u32, Vec<(String, usize)>> = BTreeMap::new();
    for tensor in model.expert_tensors().unwrap() {
        if tensor.kind != ExpertTensorKind::Routed || !tensor.bindable {
            continue;
        }
        let Some(layer) = tensor.layer else {
            continue;
        };
        tensors_by_layer
            .entry(layer)
            .or_default()
            .push((tensor.name, tensor.slice_bytes as usize));
    }
    let core = Rc::new(RefCell::new(ExpertCore {
        model: model.clone(),
        tensors_by_layer,
        next_resource: 1000,
        next_window: 1,
        pending: BTreeMap::new(),
        releases: Vec::new(),
        windows: 0,
    }));
    let mut context = Context::open(model, &dsv4_options()).unwrap();
    context
        .set_streaming_expert_demand_handler(Box::new(BenchExpertHandler {
            core: Rc::clone(&core),
        }))
        .unwrap();
    let streamed_prompt = decode_once(&mut context, vocab, &[1], 0);
    let streamed_next = decode_once(&mut context, vocab, &[2], 1);
    let streamed_samples = sample_decode_next(&mut context, vocab, 2, iterations);
    let streamed_metric = summarize(streamed_samples);
    let state = context.streaming_state().unwrap();
    assert_eq!(state.registered_expert_resources, 0);
    assert_eq!(state.total_copy_bytes, 0);
    context.clear_streaming_expert_demand_handler().unwrap();
    let core_ref = core.borrow();
    let resources: usize = core_ref.releases.iter().map(|r| r.resources).sum();
    let consume: u64 = core_ref.releases.iter().map(|r| r.consume).sum();
    let copied: u64 = core_ref.releases.iter().map(|r| r.copied).sum();
    assert!(core_ref
        .releases
        .iter()
        .all(|r| r.outcome == ExpertWindowOutcome::Completed
            && r.resources > 0
            && r.consume > 0
            && r.copied == 0));
    let result = ExpertResult {
        parity_prompt: max_abs_diff(&baseline_prompt, &streamed_prompt),
        parity_next: max_abs_diff(&baseline_next, &streamed_next),
        windows: core_ref.windows,
        resources,
        total_consume: consume,
        copied_bytes: copied,
        metric: streamed_metric,
    };
    (result, baseline_metric)
}

struct PagedResult {
    parity_prompt: f32,
    parity_next: f32,
    block_reads: u64,
    token_writes: u64,
    metric: Metric,
}

fn bench_paged(model: &Model) -> (PagedResult, Metric) {
    let vocab = model.vocab_size().unwrap();
    let n_layer = model.n_layer().unwrap();
    let n_kv_head = model.n_head_kv().unwrap();
    let n_head = model.n_head().unwrap();
    let head_dim = model.n_embd().unwrap() / n_head;
    let block_tokens = 4u32;
    let format = PagedKvFormat::F32;
    let layout =
        PagedKvLayout::new(format, n_layer, n_kv_head, head_dim, head_dim, block_tokens).unwrap();
    let iterations = 200usize;
    let mut contiguous_options = options(1);
    contiguous_options.flash_attn = FlashAttnType::Disabled;
    contiguous_options.type_k = DType::F32;
    contiguous_options.type_v = DType::F32;

    let mut contiguous = Context::open(model, &contiguous_options).unwrap();
    let expected_prompt = decode_once(&mut contiguous, vocab, &[1, 5, 6], 0);
    let expected_next = decode_once(&mut contiguous, vocab, &[7], 3);
    let contiguous_samples = sample_decode_next(&mut contiguous, vocab, 4, iterations);
    let contiguous_metric = summarize(contiguous_samples);
    drop(contiguous);

    let mut paged_options = contiguous_options.clone();
    paged_options.paged_kv = true;
    let mut paged = Context::open(model, &paged_options).unwrap();
    paged.paged_kv_configure(&layout).unwrap();
    let block_count = 64u64;
    let blocks: Vec<PagedKvExecutionBlock> = (0..block_count)
        .map(|index| {
            PagedKvExecutionBlock::zeroed(PagedKvBlockId::new(1000 + index), 7, false, &layout)
                .unwrap()
        })
        .collect();
    paged.paged_kv_register_blocks(blocks).unwrap();
    let sequence_blocks: Vec<PagedKvBlockId> = (0..block_count)
        .map(|index| PagedKvBlockId::new(1000 + index))
        .collect();
    paged
        .paged_kv_set_sequence(0, 1, 0, &sequence_blocks, 0)
        .unwrap();
    let paged_prompt = decode_once(&mut paged, vocab, &[1, 5, 6], 0);
    let paged_next = decode_once(&mut paged, vocab, &[7], 3);
    let paged_samples = sample_decode_next(&mut paged, vocab, 4, iterations);
    let paged_metric = summarize(paged_samples);
    let state = paged.streaming_state().unwrap();
    assert_eq!(state.total_copy_bytes, 0);
    let result = PagedResult {
        parity_prompt: max_abs_diff(&expected_prompt, &paged_prompt),
        parity_next: max_abs_diff(&expected_next, &paged_next),
        block_reads: state.paged_block_reads,
        token_writes: state.paged_token_writes,
        metric: paged_metric,
    };
    (result, contiguous_metric)
}

struct CombinedResult {
    parity_prompt: f32,
    parity_next: f32,
    dense_consume: u64,
    dense_copy_bytes: u64,
    paged_reads: u64,
    paged_writes: u64,
}

fn bench_combined(model: &Model) -> CombinedResult {
    let vocab = model.vocab_size().unwrap();
    let n_layer = model.n_layer().unwrap();
    let n_kv_head = model.n_head_kv().unwrap();
    let n_head = model.n_head().unwrap();
    let head_dim = model.n_embd().unwrap() / n_head;
    let layout = PagedKvLayout::new(
        PagedKvFormat::F32,
        n_layer,
        n_kv_head,
        head_dim,
        head_dim,
        2,
    )
    .unwrap();
    let tensor_name = "output.weight";
    let bytes = read_tensor(model, tensor_name);
    let mut contiguous_options = options(1);
    contiguous_options.flash_attn = FlashAttnType::Disabled;
    contiguous_options.type_k = DType::F32;
    contiguous_options.type_v = DType::F32;

    let mut baseline = Context::open(model, &contiguous_options).unwrap();
    let expected_prompt = decode_once(&mut baseline, vocab, &[1, 5, 6], 0);
    let expected_next = decode_once(&mut baseline, vocab, &[7], 3);
    drop(baseline);

    let mut combined_options = contiguous_options.clone();
    combined_options.paged_kv = true;
    let mut combined = Context::open(model, &combined_options).unwrap();
    combined.paged_kv_configure(&layout).unwrap();
    let blocks: Vec<PagedKvExecutionBlock> = [100, 101]
        .iter()
        .map(|id| {
            PagedKvExecutionBlock::zeroed(PagedKvBlockId::new(*id), 9, false, &layout).unwrap()
        })
        .collect();
    combined.paged_kv_register_blocks(blocks).unwrap();
    combined
        .paged_kv_set_sequence(
            0,
            1,
            0,
            &[PagedKvBlockId::new(100), PagedKvBlockId::new(101)],
            0,
        )
        .unwrap();
    combined
        .streaming_register_dense_buffer(
            77,
            1,
            tensor_name,
            StreamingHostBuffer::from_bytes(&bytes).unwrap(),
        )
        .unwrap();
    combined.streaming_bind_dense_buffer(77, 1, 0).unwrap();
    let prompt = decode_once(&mut combined, vocab, &[1, 5, 6], 0);
    let next = decode_once(&mut combined, vocab, &[7], 3);
    let state = combined.streaming_state().unwrap();
    let dense = combined
        .streaming_resources(Some(StreamingResourceKind::Dense))
        .unwrap()
        .into_iter()
        .find(|item| item.resource_id == 77)
        .unwrap();
    let resources = combined.streaming_resources(None).unwrap();
    let kv: Vec<_> = resources
        .iter()
        .filter(|item| item.kind == StreamingResourceKind::PagedKv)
        .collect();
    assert_eq!(kv.len(), 2);
    assert!(kv
        .iter()
        .all(|item| item.consume_count > 0 && item.write_count > 0));
    let result = CombinedResult {
        parity_prompt: max_abs_diff(&expected_prompt, &prompt),
        parity_next: max_abs_diff(&expected_next, &next),
        dense_consume: dense.consume_count,
        dense_copy_bytes: state.total_copy_bytes,
        paged_reads: state.paged_block_reads,
        paged_writes: state.paged_token_writes,
    };
    combined.paged_kv_remove_sequence(0, 1).unwrap();
    combined
        .streaming_unbind_resource(StreamingResourceKind::Dense, 77, 1, 0)
        .unwrap();
    combined
        .streaming_unregister_resource(StreamingResourceKind::Dense, 77, 1, 0)
        .unwrap();
    combined
        .paged_kv_unregister_block(PagedKvBlockId::new(100), 9)
        .unwrap();
    combined
        .paged_kv_unregister_block(PagedKvBlockId::new(101), 9)
        .unwrap();
    result
}

fn bench_lifecycle(model: &Model) -> (Metric, u64) {
    let tensor_name = "output.weight";
    let bytes = read_tensor(model, tensor_name);
    let mut context = Context::open(model, &options(1)).unwrap();
    let iterations = 500usize;
    let mut samples = Vec::with_capacity(iterations);
    for step in 0..iterations {
        let id = 1000 + step as u64;
        let mut buffer = StreamingHostBuffer::zeroed(bytes.len()).unwrap();
        buffer.as_mut_slice().copy_from_slice(&bytes);
        let begin = Instant::now();
        context
            .streaming_register_dense_buffer(id, 1, tensor_name, buffer)
            .unwrap();
        let outcome = context.streaming_bind_dense_buffer(id, 1, 0).unwrap();
        black_box(outcome);
        context
            .streaming_unbind_resource(
                StreamingResourceKind::Dense,
                id,
                1,
                outcome.binding_generation,
            )
            .unwrap();
        context
            .streaming_unregister_resource(StreamingResourceKind::Dense, id, 1, 0)
            .unwrap();
        samples.push(begin.elapsed().as_nanos() as u64);
    }
    let state = context.streaming_state().unwrap();
    assert_eq!(state.registered_dense_resources, 0);
    assert_eq!(state.bound_dense_resources, 0);
    assert_eq!(state.total_copy_bytes, 0);
    (summarize(samples), state.total_dense_consumptions)
}

fn qwen2moe_options(paged: bool) -> ContextOptions {
    let mut options = ContextOptions::default();
    options.n_ctx = 512;
    options.n_threads = 1;
    options.n_threads_batch = 1;
    options.n_batch = 16;
    options.n_ubatch = 16;
    options.n_seq_max = 1;
    options.flash_attn = FlashAttnType::Disabled;
    options.type_k = DType::F32;
    options.type_v = DType::F32;
    options.paged_kv = paged;
    options
}

fn sample_decode_next_with_observation(
    context: &mut Context,
    vocab: u32,
    start_position: u32,
    iterations: usize,
) -> Vec<u64> {
    let mut samples = Vec::with_capacity(iterations);
    for step in 0..iterations {
        let token = 3 + (step % 20) as u32;
        let mut builder = BatchBuilder::new(vocab);
        builder
            .push(token, start_position + step as u32, true)
            .unwrap();
        let batch = builder.build().unwrap();
        let begin = Instant::now();
        context.decode(&batch).expect("decode");
        context.synchronize();
        let state = context.streaming_state().expect("state");
        let resources = context.streaming_resources(None).expect("resources");
        black_box((state, resources));
        samples.push(begin.elapsed().as_nanos() as u64);
    }
    samples
}

fn bench_replacement(model: &Model) -> Metric {
    let tensor_name = "output.weight";
    let bytes = read_tensor(model, tensor_name);
    let mut context = Context::open(model, &options(1)).unwrap();
    let first_id = 2101u64;
    let second_id = 2102u64;
    context
        .streaming_register_dense_buffer(
            first_id,
            1,
            tensor_name,
            StreamingHostBuffer::from_bytes(&bytes).unwrap(),
        )
        .unwrap();
    context
        .streaming_register_dense_buffer(
            second_id,
            1,
            tensor_name,
            StreamingHostBuffer::from_bytes(&bytes).unwrap(),
        )
        .unwrap();
    let mut outcome = context.streaming_bind_dense_buffer(first_id, 1, 0).unwrap();
    let iterations = 500usize;
    let mut samples = Vec::with_capacity(iterations);
    for step in 0..iterations {
        let next_id = if step % 2 == 0 { second_id } else { first_id };
        let begin = Instant::now();
        outcome = context
            .streaming_bind_dense_buffer(next_id, 1, outcome.binding_generation)
            .expect("replacement bind");
        black_box(outcome);
        samples.push(begin.elapsed().as_nanos() as u64);
    }
    assert_eq!(outcome.replaced_count, 1);
    assert_eq!(outcome.copied_bytes, 0);
    let active = if iterations.is_multiple_of(2) {
        first_id
    } else {
        second_id
    };
    context.synchronize();
    context
        .streaming_unbind_resource(
            StreamingResourceKind::Dense,
            active,
            1,
            outcome.binding_generation,
        )
        .unwrap();
    context
        .streaming_unregister_resource(StreamingResourceKind::Dense, first_id, 1, 0)
        .unwrap();
    context
        .streaming_unregister_resource(StreamingResourceKind::Dense, second_id, 1, 0)
        .unwrap();
    let state = context.streaming_state().unwrap();
    assert_eq!(state.registered_dense_resources, 0);
    assert_eq!(state.bound_dense_resources, 0);
    summarize(samples)
}

struct AllThreeResult {
    parity_prompt: f32,
    parity_next: f32,
    parity_next2: f32,
    dense_consume: u64,
    expert_consume: u64,
    expert_windows: usize,
    expert_resources: usize,
    expert_copied: u64,
    paged_reads: u64,
    paged_writes: u64,
    allthree_metric: Metric,
    baseline_metric: Metric,
    observation_metric: Metric,
}

fn bench_all_three(model: &Model) -> AllThreeResult {
    let vocab = model.vocab_size().unwrap();
    let iterations = 100usize;
    let tensor_name = "blk.0.attn_v.weight";
    let bytes = read_tensor(model, tensor_name);

    // Contiguous baseline: prompt + two autoregressive tokens + decode-next.
    let mut baseline = Context::open(model, &qwen2moe_options(false)).unwrap();
    let expected_prompt = decode_once(&mut baseline, vocab, &[1, 5, 6], 0);
    let expected_next = decode_once(&mut baseline, vocab, &[7], 3);
    let expected_next2 = decode_once(&mut baseline, vocab, &[8], 4);
    let baseline_samples = sample_decode_next(&mut baseline, vocab, 5, iterations);
    let baseline_metric = summarize(baseline_samples);
    drop(baseline);

    let n_layer = model.n_layer().unwrap();
    let n_head = model.n_head().unwrap();
    let n_kv_head = model.n_head_kv().unwrap();
    let head_dim = model.n_embd().unwrap() / n_head;
    let block_tokens = 2u32;
    let layout = PagedKvLayout::new(
        PagedKvFormat::F32,
        n_layer,
        n_kv_head,
        head_dim,
        head_dim,
        block_tokens,
    )
    .unwrap();
    // Enough blocks for prompt + 2 + 100 + 100 decode-next tokens (205 tokens).
    let block_count = 128u64;
    let block_generation = 7u64;
    let mut combined = Context::open(model, &qwen2moe_options(true)).unwrap();
    combined.paged_kv_configure(&layout).unwrap();
    let blocks: Vec<PagedKvExecutionBlock> = (0..block_count)
        .map(|index| {
            PagedKvExecutionBlock::zeroed(
                PagedKvBlockId::new(2000 + index),
                block_generation,
                false,
                &layout,
            )
            .unwrap()
        })
        .collect();
    combined.paged_kv_register_blocks(blocks).unwrap();
    let sequence_blocks: Vec<PagedKvBlockId> = (0..block_count)
        .map(|index| PagedKvBlockId::new(2000 + index))
        .collect();
    combined
        .paged_kv_set_sequence(0, 1, 0, &sequence_blocks, 0)
        .unwrap();
    let dense_id = 77u64;
    combined
        .streaming_register_dense_buffer(
            dense_id,
            1,
            tensor_name,
            StreamingHostBuffer::from_bytes(&bytes).unwrap(),
        )
        .unwrap();
    combined
        .streaming_bind_dense_buffer(dense_id, 1, 0)
        .unwrap();

    let mut tensors_by_layer: BTreeMap<u32, Vec<(String, usize)>> = BTreeMap::new();
    for tensor in model.expert_tensors().unwrap() {
        if tensor.kind != ExpertTensorKind::Routed || !tensor.bindable {
            continue;
        }
        let Some(layer) = tensor.layer else {
            continue;
        };
        tensors_by_layer
            .entry(layer)
            .or_default()
            .push((tensor.name, tensor.slice_bytes as usize));
    }
    let core = Rc::new(RefCell::new(ExpertCore {
        model: model.clone(),
        tensors_by_layer,
        next_resource: 5000,
        next_window: 1,
        pending: BTreeMap::new(),
        releases: Vec::new(),
        windows: 0,
    }));
    combined
        .set_streaming_expert_demand_handler(Box::new(BenchExpertHandler {
            core: Rc::clone(&core),
        }))
        .unwrap();

    let prompt = decode_once(&mut combined, vocab, &[1, 5, 6], 0);
    let next = decode_once(&mut combined, vocab, &[7], 3);
    let next2 = decode_once(&mut combined, vocab, &[8], 4);
    let allthree_samples = sample_decode_next(&mut combined, vocab, 5, iterations);
    let allthree_metric = summarize(allthree_samples);
    let observation_samples = sample_decode_next_with_observation(
        &mut combined,
        vocab,
        5 + iterations as u32,
        iterations,
    );
    let observation_metric = summarize(observation_samples);

    let state = combined.streaming_state().unwrap();
    let dense = combined
        .streaming_resources(Some(StreamingResourceKind::Dense))
        .unwrap()
        .into_iter()
        .find(|item| item.resource_id == dense_id)
        .unwrap();
    let core_ref = core.borrow();
    let expert_resources: usize = core_ref.releases.iter().map(|r| r.resources).sum();
    let expert_consume: u64 = core_ref.releases.iter().map(|r| r.consume).sum();
    let expert_copied: u64 = core_ref.releases.iter().map(|r| r.copied).sum();
    assert!(core_ref
        .releases
        .iter()
        .all(|r| r.outcome == ExpertWindowOutcome::Completed
            && r.resources > 0
            && r.consume > 0
            && r.copied == 0));
    assert_eq!(core_ref.pending.len(), 0);
    let windows = core_ref.windows;
    drop(core_ref);
    assert!(state.total_dense_consumptions > 0);
    assert!(state.total_expert_consumptions > 0);
    assert!(state.paged_block_reads > 0);
    assert!(state.paged_token_writes > 0);
    assert_eq!(state.total_copy_bytes, 0);
    assert_eq!(dense.copied_bytes, 0);
    assert_eq!(
        dense.placement,
        forge_core::StreamingPlacement::ExternalHost
    );

    combined.clear_streaming_expert_demand_handler().unwrap();
    combined.synchronize();
    combined.paged_kv_remove_sequence(0, 1).unwrap();
    combined
        .streaming_unbind_resource(StreamingResourceKind::Dense, dense_id, 1, 0)
        .unwrap();
    combined
        .streaming_unregister_resource(StreamingResourceKind::Dense, dense_id, 1, 0)
        .unwrap();
    for block in &sequence_blocks {
        combined
            .paged_kv_unregister_block(*block, block_generation)
            .unwrap();
    }
    let final_state = combined.streaming_state().unwrap();
    assert_eq!(final_state.registered_dense_resources, 0);
    assert_eq!(final_state.registered_expert_resources, 0);
    assert_eq!(final_state.paged_registered_blocks, 0);
    drop(combined);

    AllThreeResult {
        parity_prompt: max_abs_diff(&expected_prompt, &prompt),
        parity_next: max_abs_diff(&expected_next, &next),
        parity_next2: max_abs_diff(&expected_next2, &next2),
        dense_consume: dense.consume_count,
        expert_consume,
        expert_windows: windows,
        expert_resources,
        expert_copied,
        paged_reads: state.paged_block_reads,
        paged_writes: state.paged_token_writes,
        allthree_metric,
        baseline_metric,
        observation_metric,
    }
}

fn main() {
    set_log_quiet(true);
    let dense_model = load_model(&fixture("tiny-llama.gguf"));
    let expert_model = load_model(&fixture("tiny-dsv4.gguf"));
    let qwen2moe_model = load_model(&fixture("tiny-qwen2moe.gguf"));

    let dense = bench_dense(&dense_model);
    let (expert, expert_baseline) = bench_expert(&expert_model);
    let (paged, paged_baseline) = bench_paged(&dense_model);
    let combined = bench_combined(&dense_model);
    let (lifecycle_metric, lifecycle_consume) = bench_lifecycle(&dense_model);
    let replacement_metric = bench_replacement(&dense_model);
    let all_three = bench_all_three(&qwen2moe_model);

    let dense_json = format!(
        "{{\"tensor\":\"blk.0.attn_v.weight\",\"parity\":{{\"prompt_max_abs_diff\":{:.9},\"next_max_abs_diff\":{:.9}}},\"consume_count\":{},\"copied_bytes\":{},\"decode_next\":{},\"baseline_decode_next\":{}}}",
        dense.parity_prompt,
        dense.parity_next,
        dense.consume_count,
        dense.copied_bytes,
        metric_json(&dense.metric),
        metric_json(&dense.baseline_metric),
    );
    let expert_json = format!(
        "{{\"parity\":{{\"prompt_max_abs_diff\":{:.9},\"next_max_abs_diff\":{:.9}}},\"windows\":{},\"resources_registered\":{},\"total_consume_count\":{},\"copied_bytes\":{},\"decode_next\":{},\"baseline_decode_next\":{}}}",
        expert.parity_prompt,
        expert.parity_next,
        expert.windows,
        expert.resources,
        expert.total_consume,
        expert.copied_bytes,
        metric_json(&expert.metric),
        metric_json(&expert_baseline),
    );
    let paged_json = format!(
        "{{\"format\":\"F32\",\"block_tokens\":4,\"parity\":{{\"prompt_max_abs_diff\":{:.9},\"next_max_abs_diff\":{:.9}}},\"paged_block_reads\":{},\"paged_token_writes\":{},\"copied_bytes\":0,\"paged_decode_next\":{},\"contiguous_decode_next\":{}}}",
        paged.parity_prompt,
        paged.parity_next,
        paged.block_reads,
        paged.token_writes,
        metric_json(&paged.metric),
        metric_json(&paged_baseline),
    );
    let combined_json = format!(
        "{{\"parity\":{{\"prompt_max_abs_diff\":{:.9},\"next_max_abs_diff\":{:.9}}},\"dense_consume_count\":{},\"dense_copied_bytes\":{},\"paged_block_reads\":{},\"paged_token_writes\":{}}}",
        combined.parity_prompt,
        combined.parity_next,
        combined.dense_consume,
        combined.dense_copy_bytes,
        combined.paged_reads,
        combined.paged_writes,
    );
    let all_three_json = format!(
        "{{\"fixture\":\"tiny-qwen2moe.gguf\",\"architecture\":\"qwen2moe\",\"parity\":{{\"prompt_max_abs_diff\":{:.9},\"next_max_abs_diff\":{:.9},\"next2_max_abs_diff\":{:.9}}},\"dense_consume_count\":{},\"expert_consume_count\":{},\"expert_windows\":{},\"expert_resources_registered\":{},\"expert_copied_bytes\":{},\"paged_block_reads\":{},\"paged_token_writes\":{},\"copied_bytes\":0,\"decode_next\":{},\"baseline_decode_next\":{},\"decode_next_with_observation\":{}}}",
        all_three.parity_prompt,
        all_three.parity_next,
        all_three.parity_next2,
        all_three.dense_consume,
        all_three.expert_consume,
        all_three.expert_windows,
        all_three.expert_resources,
        all_three.expert_copied,
        all_three.paged_reads,
        all_three.paged_writes,
        metric_json(&all_three.allthree_metric),
        metric_json(&all_three.baseline_metric),
        metric_json(&all_three.observation_metric),
    );
    let unified_json = format!(
        "{{\"dense_plus_paged_kv\":{combined_json},\"all_three_qwen2moe\":{all_three_json},\"lifecycle\":{{\"register_bind_unbind_unregister\":{},\"replacement_bind\":{},\"model_total_dense_consumptions\":{},\"leaked_registered_resources\":0,\"leaked_bound_resources\":0,\"copied_bytes\":0}}}}",
        metric_json(&lifecycle_metric),
        metric_json(&replacement_metric),
        lifecycle_consume,
    );
    let cpu = escape_json(&cpu_model());
    let json = format!(
        "{{\"schema_version\":1,\"benchmark\":\"streaming_native_execution\",\"contract_version\":1,\"hardware\":{{\"cpu\":\"{cpu}\"}},\"backend\":\"CPU\",\"fixtures\":{{\"dense\":\"tiny-llama.gguf\",\"expert\":\"tiny-dsv4.gguf\",\"all_three\":\"tiny-qwen2moe.gguf\"}},\"dense\":{dense_json},\"expert\":{expert_json},\"paged_kv\":{paged_json},\"unified\":{unified_json},\"notes\":[\"Tiny fixture timings are correctness-oriented microbenchmarks, not throughput claims for larger models.\",\"Native CPU MUL_MAT consumed caller-owned external dense buffers directly with consume_count>0 and copied_bytes=0.\",\"Dynamic expert callback registered/bound actual selected routed-expert slices in external aligned buffers; native MUL_MAT_ID consume_count>0, copied_bytes=0, and all windows released.\",\"Paged-KV counters prove direct external host block reads/writes over the bound block table with zero contiguous-cache copy.\",\"tiny-qwen2moe exercises dense external MUL_MAT, dynamic external expert MUL_MAT_ID and external paged-KV attention simultaneously in one deterministic native CPU context/session.\",\"No local real model supports all three categories: validated paged-KV requires standard non-MLA attention while the local MoE DeepSeek-Coder-V2-Lite uses MLA. Real-model evidence covers Qwen2.5-1.5B dense+paged and DeepSeek-Coder-V2-Lite dense+dynamic-experts; deterministic all-three validation is not a real-model claim.\"]}}\n"
    );
    println!("{json}");
}
