//! Opt-in real-model validation of R11.7 native external paged-KV execution.
//!
//! Requires a local standard-attention GGUF (for example Qwen2.5-1.5B):
//!
//! ```text
//! FORGE_PAGED_KV_MODEL=/path/to/model.gguf \
//!   cargo test -p forge-core --test paged_kv_native_real -- --ignored --nocapture
//! ```
//!
//! The test opens an ordinary contiguous context and a paged-KV context over
//! the same model, decodes the same prompt and next token, and compares the
//! logits. It also reports native read/write counters proving the paged path
//! used external blocks.

mod support;

use forge_core::model::set_log_quiet;
use forge_core::{
    BatchBuilder, Context, ContextOptions, DType, EncodeOptions, FlashAttnType, Model,
    ModelLoadMode, ModelOptions, PagedKvBlockId, PagedKvExecutionBlock, PagedKvFormat,
    PagedKvLayout, Tokenizer,
};
use std::path::PathBuf;
use std::time::Instant;

fn model_path() -> PathBuf {
    let value = std::env::var_os("FORGE_PAGED_KV_NATIVE_MODEL")
        .or_else(|| std::env::var_os("FORGE_PAGED_KV_MODEL"))
        .unwrap_or_else(|| {
            panic!("set FORGE_PAGED_KV_NATIVE_MODEL or FORGE_PAGED_KV_MODEL to a local GGUF model")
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

fn run_case(
    model: &Model,
    prompt: &[u32],
    tokenizer: &Tokenizer<'_>,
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
    let started = Instant::now();

    let mut baseline =
        Context::open(model, &options(flash, dtype, false)).expect("baseline context");
    let baseline_prompt = decode_last_logits(&mut baseline, vocab, prompt, 0);
    let next = argmax(&baseline_prompt);
    let baseline_next = decode_last_logits(&mut baseline, vocab, &[next], prompt.len() as u32);

    let mut paged = Context::open(model, &options(flash, dtype, true)).expect("paged context");
    let configured = paged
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
    paged
        .paged_kv_register_blocks(blocks)
        .expect("register host blocks");
    let ids: Vec<PagedKvBlockId> = (0..block_count)
        .map(|index| PagedKvBlockId::new(1000 + index as u64))
        .collect();
    paged
        .paged_kv_set_sequence(0, 1, 0, &ids, 0)
        .expect("bind sequence");

    let paged_prompt = decode_last_logits(&mut paged, vocab, prompt, 0);
    paged.synchronize();
    let state_prompt = paged.paged_kv_execution_state().expect("state");
    assert_eq!(
        state_prompt.total_token_writes,
        (prompt.len() as u64) * n_layer as u64
    );
    assert!(state_prompt.total_block_reads > 0);
    assert_eq!(state_prompt.registered_blocks, block_count);

    let paged_next = decode_last_logits(&mut paged, vocab, &[next], prompt.len() as u32);
    paged.synchronize();
    let state_next = paged.paged_kv_execution_state().expect("state after next");
    assert_eq!(
        state_next.total_token_writes,
        (total_tokens as u64) * n_layer as u64
    );
    assert!(state_next.total_block_reads > state_prompt.total_block_reads);

    let diff_prompt = max_abs_diff(&baseline_prompt, &paged_prompt);
    let diff_next = max_abs_diff(&baseline_next, &paged_next);
    let tolerance = if dtype == DType::F32 { 1e-5 } else { 2e-4 };
    assert!(
        diff_prompt <= tolerance,
        "{label}: prompt logits differ: max abs diff {diff_prompt} > {tolerance}"
    );
    assert!(
        diff_next <= tolerance,
        "{label}: next-token logits differ: max abs diff {diff_next} > {tolerance}"
    );
    assert_eq!(argmax(&baseline_next), argmax(&paged_next));
    let next_text = tokenizer
        .token_text(argmax(&paged_next))
        .unwrap_or_else(|_| "<unprintable>".to_string());
    let elapsed_ms = started.elapsed().as_millis();
    println!(
        "paged_kv_native_real {label}: prompt_tokens={} block_tokens={} blocks={} next_token={} next_text={:?} prompt_diff={:.9} next_diff={:.9} reads={} writes={} elapsed_ms={}",
        prompt.len(),
        block_tokens,
        block_count,
        next,
        next_text,
        diff_prompt,
        diff_next,
        state_next.total_block_reads,
        state_next.total_token_writes,
        elapsed_ms
    );
    format!(
        "{{\"label\":\"{label}\",\"format\":\"{}\",\"flash_attention\":{},\"prompt_tokens\":{},\"block_tokens\":{},\"blocks\":{},\"next_token\":{},\"prompt_max_abs_diff\":{:.9},\"next_max_abs_diff\":{:.9},\"native_attention_paged\":{},\"total_block_reads\":{},\"total_token_writes\":{},\"elapsed_ms\":{}}}",
        format.name(),
        flash == FlashAttnType::Enabled,
        prompt.len(),
        block_tokens,
        block_count,
        next,
        diff_prompt,
        diff_next,
        state_next.native_attention_paged,
        state_next.total_block_reads,
        state_next.total_token_writes,
        elapsed_ms
    )
}

#[test]
#[ignore = "requires FORGE_PAGED_KV_NATIVE_MODEL / FORGE_PAGED_KV_MODEL=<local standard-attention GGUF>"]
fn real_model_native_paged_execution_matches_contiguous_baseline() {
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
    let cases = [
        run_case(
            &model,
            &prompt,
            &tokenizer,
            FlashAttnType::Enabled,
            DType::F16,
            "flash-f16",
        ),
        run_case(
            &model,
            &prompt,
            &tokenizer,
            FlashAttnType::Enabled,
            DType::F32,
            "flash-f32",
        ),
        run_case(
            &model,
            &prompt,
            &tokenizer,
            FlashAttnType::Disabled,
            DType::F16,
            "noflash-f16",
        ),
        run_case(
            &model,
            &prompt,
            &tokenizer,
            FlashAttnType::Disabled,
            DType::F32,
            "noflash-f32",
        ),
    ];
    if let Some(out) = std::env::var_os("FORGE_PAGED_KV_NATIVE_EVIDENCE_OUT") {
        let model_path = path
            .to_string_lossy()
            .replace('\\', "\\\\")
            .replace('"', "\\\"");
        let evidence = format!(
            "{{\"schema_version\":1,\"model\":\"{}\",\"backend\":\"CPU\",\"prompt\":\"The capital of France is\",\"cases\":[{}],\"note\":\"Native CPU attention reads/writes externally registered host paged blocks directly through the bound block table; no contiguous KV copy/repack is used.\"}}\n",
            model_path,
            cases.join(",")
        );
        std::fs::write(out, evidence).expect("write evidence JSON");
    }
}
