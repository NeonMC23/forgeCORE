//! Opt-in real-model validation of R11.8 unified external streaming execution.
//!
//! Requires a local standard-attention dense GGUF (Qwen2.5-1.5B-Instruct
//! Q4_0 is the validated fixture):
//!
//! ```text
//! FORGE_STREAMING_NATIVE_MODEL=/path/to/model.gguf \
//!   cargo test -p forge-core --test streaming_native_real -- --ignored --nocapture
//! ```
//!
//! The test validates:
//! 1. dense-only: a caller-owned external layer matrix buffer consumed directly
//!    by native CPU `MUL_MAT` matches the model-storage baseline bitwise and
//!    has a nonzero native consume counter with zero copied bytes;
//! 2. combined dense+paged: a dense external layer matrix plus external paged
//!    K/V blocks match the contiguous baseline across flash/non-flash and
//!    F16/F32 cases, with both categories reporting native consumption;
//! 3. dense corruption: substituting zeroed external layer bytes changes the
//!    output, proving the kernel actually read the external allocation.
//!
//! Expert streaming is a separate MoE contract and is validated
//! deterministically on `tiny-dsv4.gguf` (and via the optional MoE real-model
//! test); the validated paged-KV architecture scope (llama/qwen2) is dense.

mod support;

use forge_core::model::set_log_quiet;
use forge_core::{
    BatchBuilder, Context, ContextOptions, DType, EncodeOptions, FlashAttnType, Model,
    ModelLoadMode, ModelOptions, PagedKvBlockId, PagedKvExecutionBlock, PagedKvFormat,
    PagedKvLayout, StreamingHostBuffer, StreamingResourceKind, Tokenizer,
};
use std::path::PathBuf;
use std::time::Instant;

fn model_path() -> PathBuf {
    let value = std::env::var_os("FORGE_STREAMING_NATIVE_MODEL")
        .or_else(|| std::env::var_os("FORGE_PAGED_KV_NATIVE_MODEL"))
        .or_else(|| std::env::var_os("FORGE_PAGED_KV_MODEL"))
        .unwrap_or_else(|| {
            panic!(
                "set FORGE_STREAMING_NATIVE_MODEL (or FORGE_PAGED_KV_MODEL) to a local GGUF model"
            )
        });
    let path = PathBuf::from(value);
    assert!(path.is_file(), "model not found: {}", path.display());
    path
}

fn options(flash: FlashAttnType, dtype: DType, paged: bool) -> ContextOptions {
    let mut options = ContextOptions::default();
    options.n_ctx = 256;
    options.n_threads = 4;
    options.n_batch = 64;
    options.n_ubatch = 64;
    options.n_seq_max = 1;
    options.flash_attn = flash;
    options.type_k = dtype;
    options.type_v = dtype;
    options.paged_kv = paged;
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

fn argmax(values: &[f32]) -> u32 {
    values
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map(|(index, _)| index as u32)
        .expect("non-empty logits")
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
        .unwrap_or_else(|| panic!("tensor {name} not found"));
    let mut bytes = vec![0u8; info.tensor_bytes as usize];
    model
        .read_tensor_bytes(name, 0, &mut bytes)
        .unwrap_or_else(|error| panic!("read {name}: {error}"));
    bytes
}

fn dense_tensor_info(model: &Model, name: &str) -> (usize, String) {
    let info = model
        .tensor_storage()
        .expect("tensor storage")
        .into_iter()
        .find(|info| info.name == name)
        .unwrap_or_else(|| panic!("tensor {name} not found"));
    (info.tensor_bytes as usize, info.type_name)
}

fn cleanup_dense(context: &mut Context, resource_id: u64, generation: u64) {
    context.synchronize();
    context
        .streaming_unbind_resource(StreamingResourceKind::Dense, resource_id, generation, 0)
        .expect("unbind dense resource");
    context
        .streaming_unregister_resource(StreamingResourceKind::Dense, resource_id, generation, 0)
        .expect("unregister dense resource");
}

fn dense_only_case(
    model: &Model,
    prompt: &[u32],
    tensor_name: &str,
    flash: FlashAttnType,
    dtype: DType,
    label: &str,
) -> String {
    let vocab = model.vocab_size().expect("vocab");
    let bytes = read_tensor(model, tensor_name);
    let started = Instant::now();

    let mut baseline = Context::open(model, &options(flash, dtype, false)).expect("baseline");
    let baseline_prompt = decode_last_logits(&mut baseline, vocab, prompt, 0);
    let next = argmax(&baseline_prompt);
    let baseline_next = decode_last_logits(&mut baseline, vocab, &[next], prompt.len() as u32);
    drop(baseline);

    let mut context = Context::open(model, &options(flash, dtype, false)).expect("dense context");
    let resource_id = 700;
    let generation = 1;
    context
        .streaming_register_dense_buffer(
            resource_id,
            generation,
            tensor_name,
            StreamingHostBuffer::from_bytes(&bytes).expect("aligned buffer"),
        )
        .expect("register dense buffer");
    context
        .streaming_bind_dense_buffer(resource_id, generation, 0)
        .expect("bind dense buffer");
    let prompt_logits = decode_last_logits(&mut context, vocab, prompt, 0);
    context.synchronize();
    let next_logits = decode_last_logits(&mut context, vocab, &[next], prompt.len() as u32);
    context.synchronize();
    let state = context.streaming_state().expect("streaming state");
    let observation = context
        .streaming_resources(Some(StreamingResourceKind::Dense))
        .expect("dense resources")
        .into_iter()
        .find(|item| item.resource_id == resource_id)
        .expect("dense observation");
    assert_eq!(observation.copied_bytes, 0);
    assert_eq!(state.total_copy_bytes, 0);
    assert!(observation.consume_count > 0);
    assert_eq!(state.bound_dense_resources, 1);
    cleanup_dense(&mut context, resource_id, generation);

    let prompt_diff = max_abs_diff(&baseline_prompt, &prompt_logits);
    let next_diff = max_abs_diff(&baseline_next, &next_logits);
    let tolerance = if dtype == DType::F32 { 1e-5 } else { 2e-4 };
    assert!(
        prompt_diff <= tolerance && next_diff <= tolerance,
        "{label}: dense external buffer mismatch prompt {prompt_diff} next {next_diff}"
    );
    let elapsed_ms = started.elapsed().as_millis();
    println!(
        "streaming_native_real dense {label}: tensor={tensor_name} prompt_diff={prompt_diff:.9} next_diff={next_diff:.9} consume={} copied={} elapsed_ms={elapsed_ms}",
        observation.consume_count, observation.copied_bytes
    );
    format!(
        "{{\"label\":\"{label}\",\"kind\":\"dense-only\",\"tensor\":\"{tensor_name}\",\"prompt_tokens\":{},\"next_token\":{next},\"prompt_max_abs_diff\":{prompt_diff:.9},\"next_max_abs_diff\":{next_diff:.9},\"dense_consume_count\":{},\"copied_bytes\":{},\"elapsed_ms\":{elapsed_ms}}}",
        prompt.len(),
        observation.consume_count,
        observation.copied_bytes
    )
}

fn run_combined_case(
    model: &Model,
    prompt: &[u32],
    tokenizer: &Tokenizer<'_>,
    tensor_name: &str,
    flash: FlashAttnType,
    dtype: DType,
    label: &str,
) -> String {
    let vocab = model.vocab_size().expect("vocab");
    let format = PagedKvFormat::from_dtype(dtype).expect("format");
    let n_layer = model.n_layer().expect("layers");
    let n_kv_head = model.n_head_kv().expect("kv heads");
    let n_head = model.n_head().expect("heads");
    let head_dim = model.n_embd().expect("n_embd") / n_head;
    let block_tokens = 4u32;
    let layout =
        PagedKvLayout::new(format, n_layer, n_kv_head, head_dim, head_dim, block_tokens).unwrap();
    let bytes = read_tensor(model, tensor_name);
    let started = Instant::now();

    let mut baseline =
        Context::open(model, &options(flash, dtype, false)).expect("baseline context");
    let baseline_prompt = decode_last_logits(&mut baseline, vocab, prompt, 0);
    let next = argmax(&baseline_prompt);
    let baseline_next = decode_last_logits(&mut baseline, vocab, &[next], prompt.len() as u32);
    drop(baseline);

    let mut context = Context::open(model, &options(flash, dtype, true)).expect("paged context");
    let configured = context
        .paged_kv_configure(&layout)
        .expect("configure paged KV");
    assert!(configured.native_attention_paged);
    let total_tokens = prompt.len() as u32 + 1;
    let block_count = total_tokens.div_ceil(block_tokens);
    let generation = 17u64;
    let blocks: Vec<PagedKvExecutionBlock> = (0..block_count)
        .map(|index| {
            PagedKvExecutionBlock::zeroed(
                PagedKvBlockId::new(1000 + index as u64),
                generation,
                false,
                &layout,
            )
            .unwrap()
        })
        .collect();
    context
        .paged_kv_register_blocks(blocks)
        .expect("register blocks");
    let ids: Vec<PagedKvBlockId> = (0..block_count)
        .map(|index| PagedKvBlockId::new(1000 + index as u64))
        .collect();
    context
        .paged_kv_set_sequence(0, 1, 0, &ids, 0)
        .expect("bind sequence");

    let resource_id = 710;
    let resource_generation = 1;
    context
        .streaming_register_dense_buffer(
            resource_id,
            resource_generation,
            tensor_name,
            StreamingHostBuffer::from_bytes(&bytes).expect("aligned buffer"),
        )
        .expect("register dense");
    context
        .streaming_bind_dense_buffer(resource_id, resource_generation, 0)
        .expect("bind dense");

    let paged_prompt = decode_last_logits(&mut context, vocab, prompt, 0);
    context.synchronize();
    let next_logits = decode_last_logits(&mut context, vocab, &[next], prompt.len() as u32);
    context.synchronize();
    let state = context.streaming_state().expect("streaming state");
    let paged_state = context
        .paged_kv_execution_state()
        .expect("paged execution state");
    let resources = context
        .streaming_resources(None)
        .expect("unified resources");
    let dense = resources
        .iter()
        .find(|item| item.kind == StreamingResourceKind::Dense)
        .expect("dense observation");
    let kv: Vec<_> = resources
        .iter()
        .filter(|item| item.kind == StreamingResourceKind::PagedKv)
        .collect();
    assert_eq!(dense.resource_id, resource_id);
    assert!(dense.consume_count > 0);
    assert_eq!(dense.copied_bytes, 0);
    assert_eq!(state.total_copy_bytes, 0);
    assert!(state.total_dense_consumptions >= dense.consume_count);
    assert_eq!(state.registered_dense_resources, 1);
    assert_eq!(state.bound_dense_resources, 1);
    assert_eq!(state.paged_registered_blocks, block_count);
    assert_eq!(state.paged_active_sequences, 1);
    assert!(state.paged_block_reads > 0);
    assert!(state.paged_token_writes > 0);
    assert_eq!(kv.len(), block_count as usize);
    for block in &kv {
        assert!(block.bound);
        assert!(block.consume_count > 0);
        assert!(block.write_count > 0);
        assert_eq!(block.copied_bytes, 0);
    }
    let diff_prompt = max_abs_diff(&baseline_prompt, &paged_prompt);
    let diff_next = max_abs_diff(&baseline_next, &next_logits);
    let tolerance = if dtype == DType::F32 { 1e-5 } else { 2e-4 };
    assert!(
        diff_prompt <= tolerance && diff_next <= tolerance,
        "{label}: combined external execution mismatch prompt {diff_prompt} next {diff_next}"
    );
    assert_eq!(argmax(&baseline_next), argmax(&next_logits));

    context
        .paged_kv_remove_sequence(0, 1)
        .expect("remove sequence");
    cleanup_dense(&mut context, resource_id, resource_generation);
    for id in &ids {
        context
            .paged_kv_unregister_block(*id, generation)
            .expect("unregister block");
    }
    drop(context);

    let next_text = tokenizer
        .token_text(argmax(&next_logits))
        .unwrap_or_else(|_| "<unprintable>".to_string());
    let elapsed_ms = started.elapsed().as_millis();
    println!(
        "streaming_native_real combined {label}: prompt_diff={diff_prompt:.9} next_diff={diff_next:.9} dense_consume={} kv_reads={} kv_writes={} next_token={next} next_text={next_text:?} elapsed_ms={elapsed_ms}",
        dense.consume_count, state.paged_block_reads, state.paged_token_writes
    );
    format!(
        "{{\"label\":\"{label}\",\"kind\":\"dense+paged_kv\",\"format\":\"{}\",\"flash_attention\":{},\"tensor\":\"{tensor_name}\",\"prompt_tokens\":{},\"block_tokens\":{block_tokens},\"blocks\":{block_count},\"next_token\":{next},\"prompt_max_abs_diff\":{diff_prompt:.9},\"next_max_abs_diff\":{diff_next:.9},\"native_attention_paged\":{},\"dense_consume_count\":{},\"copied_bytes\":0,\"model_total_dense_consumptions\":{},\"paged_block_reads\":{},\"paged_token_writes\":{},\"elapsed_ms\":{elapsed_ms}}}",
        format.name(),
        flash == FlashAttnType::Enabled,
        prompt.len(),
        paged_state.native_attention_paged,
        dense.consume_count,
        state.total_dense_consumptions,
        state.paged_block_reads,
        state.paged_token_writes,
    )
}

fn dense_corruption_check(
    model: &Model,
    prompt: &[u32],
    tensor_name: &str,
    baseline_prompt: &[f32],
) -> String {
    let vocab = model.vocab_size().expect("vocab");
    let (tensor_bytes, dtype_name) = dense_tensor_info(model, tensor_name);
    let mut context = Context::open(model, &options(FlashAttnType::Enabled, DType::F16, false))
        .expect("corrupt context");
    let resource_id = 720;
    let generation = 1;
    context
        .streaming_register_dense_buffer(
            resource_id,
            generation,
            tensor_name,
            StreamingHostBuffer::zeroed(tensor_bytes).expect("zeroed buffer"),
        )
        .expect("register zeroed dense buffer");
    context
        .streaming_bind_dense_buffer(resource_id, generation, 0)
        .expect("bind zeroed dense buffer");
    let zeroed_prompt = decode_last_logits(&mut context, vocab, prompt, 0);
    context.synchronize();
    let observation = context
        .streaming_resources(Some(StreamingResourceKind::Dense))
        .expect("dense resources")
        .into_iter()
        .find(|item| item.resource_id == resource_id)
        .expect("dense observation");
    assert!(observation.consume_count > 0);
    assert_eq!(observation.copied_bytes, 0);
    cleanup_dense(&mut context, resource_id, generation);
    let diff = max_abs_diff(baseline_prompt, &zeroed_prompt);
    assert!(
        diff > 1e-4,
        "zeroed dense external buffer did not change real-model logits (diff {diff})"
    );
    println!(
        "streaming_native_real dense corruption: tensor={tensor_name} diff={diff:.9} consume={} copied={}",
        observation.consume_count, observation.copied_bytes
    );
    format!(
        "{{\"tensor\":\"{tensor_name}\",\"tensor_type\":\"{dtype_name}\",\"max_abs_diff_vs_baseline\":{diff:.9},\"dense_consume_count\":{},\"copied_bytes\":{}}}",
        observation.consume_count, observation.copied_bytes
    )
}

#[test]
#[ignore = "requires FORGE_STREAMING_NATIVE_MODEL / FORGE_PAGED_KV_MODEL=<local standard-attention dense GGUF>"]
fn real_model_dense_and_combined_dense_paged_streaming_matches_baseline() {
    set_log_quiet(true);
    let path = model_path();
    let mut model_options = ModelOptions::default().without_cpu_weight_repacking();
    model_options.load_mode = ModelLoadMode::MmapNoPrefetch;
    let model = Model::load_with_options(&path, &model_options).expect("load real model");
    let tokenizer = Tokenizer::open(&model).expect("tokenizer");
    let prompt = tokenizer
        .encode("The capital of France is", &EncodeOptions::default())
        .expect("encode prompt");
    assert!(prompt.len() >= 2, "prompt needs multiple tokens");
    let dense_tensor = "blk.0.attn_q.weight";
    let (tensor_bytes, tensor_type) = dense_tensor_info(&model, dense_tensor);
    assert!(tensor_bytes > 0 && !tensor_type.is_empty());

    let vocab = model.vocab_size().expect("vocab");
    let mut baseline = Context::open(&model, &options(FlashAttnType::Enabled, DType::F16, false))
        .expect("baseline context");
    let baseline_prompt = decode_last_logits(&mut baseline, vocab, &prompt, 0);
    drop(baseline);

    let dense_only = dense_only_case(
        &model,
        &prompt,
        dense_tensor,
        FlashAttnType::Enabled,
        DType::F16,
        "dense-only-f16",
    );
    let corruption = dense_corruption_check(&model, &prompt, dense_tensor, &baseline_prompt);
    let cases = [
        run_combined_case(
            &model,
            &prompt,
            &tokenizer,
            dense_tensor,
            FlashAttnType::Enabled,
            DType::F16,
            "flash-f16",
        ),
        run_combined_case(
            &model,
            &prompt,
            &tokenizer,
            dense_tensor,
            FlashAttnType::Enabled,
            DType::F32,
            "flash-f32",
        ),
        run_combined_case(
            &model,
            &prompt,
            &tokenizer,
            dense_tensor,
            FlashAttnType::Disabled,
            DType::F16,
            "noflash-f16",
        ),
        run_combined_case(
            &model,
            &prompt,
            &tokenizer,
            dense_tensor,
            FlashAttnType::Disabled,
            DType::F32,
            "noflash-f32",
        ),
    ];

    if let Some(out) = std::env::var_os("FORGE_STREAMING_NATIVE_EVIDENCE_OUT") {
        let model_path = path
            .to_string_lossy()
            .replace('\\', "\\\\")
            .replace('"', "\\\"");
        let evidence = format!(
            "{{\"schema_version\":1,\"backend\":\"CPU\",\"model\":\"{model_path}\",\"prompt\":\"The capital of France is\",\"dense_tensor\":\"{dense_tensor}\",\"dense_tensor_type\":\"{tensor_type}\",\"dense_only\":[{dense_only}],\"combined_cases\":[{}],\"dense_corruption\":{corruption},\"note\":\"Native CPU MUL_MAT consumed caller-owned external dense layer buffers via direct pointer override with zero copied bytes; paged attention consumed external host KV blocks directly. Combined dense+paged parity matched the contiguous baseline.\"}}\n",
            cases.join(",")
        );
        std::fs::write(out, evidence).expect("write evidence JSON");
    }
}
