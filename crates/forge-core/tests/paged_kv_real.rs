//! Opt-in real-model validation of the R11.6 explicit paged-KV copy bridge.
//!
//! Requires a local standard-attention GGUF:
//!
//! ```text
//! FORGE_PAGED_KV_MODEL=/path/to/model.gguf \
//!   cargo test -p forge-core --test paged_kv_real -- --ignored --nocapture
//! ```
//!
//! This proves that caller-owned paged host blocks backed by native sequence
//! state produce the same next-token logits as the contiguous native baseline.
//! It does not claim native PagedAttention; notice remains contiguous inside
//! the native context.

mod support;

use forge_core::model::set_log_quiet;
use forge_core::{
    BatchBuilder, Context, ContextOptions, DType, FlashAttnType, Model, ModelLoadMode,
    ModelOptions, PagedKvBlockId, PagedKvBlockMut, PagedKvBlockRef, PagedKvBlockTable,
    PagedKvFormat, PagedKvLayout, Tokenizer,
};
use std::path::PathBuf;
use std::time::Instant;

fn model_path() -> PathBuf {
    support::external_fixture_path(
        "FORGE_PAGED_KV_MODEL",
        "deepseek_or_standard_paged_kv_real_validation",
    )
}

fn options(flash: FlashAttnType, dtype: DType) -> ContextOptions {
    let mut options = ContextOptions::default();
    options.n_ctx = 256;
    options.n_threads = 4;
    options.n_batch = 64;
    options.n_ubatch = 64;
    options.n_seq_max = 1;
    options.flash_attn = flash;
    options.type_k = dtype;
    options.type_v = dtype;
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

struct Blocks {
    entries: Vec<(PagedKvBlockId, u64, Vec<u8>, Vec<u8>)>,
}

impl Blocks {
    fn new(ids: &[u64], generation: u64, layout: &PagedKvLayout) -> Self {
        Self {
            entries: ids
                .iter()
                .map(|&raw| {
                    (
                        PagedKvBlockId::new(raw),
                        generation,
                        vec![0u8; layout.block_bytes_k()],
                        vec![0u8; layout.block_bytes_v()],
                    )
                })
                .collect(),
        }
    }

    fn views_mut(&mut self) -> Vec<PagedKvBlockMut<'_>> {
        self.entries
            .iter_mut()
            .map(|(id, generation, k, v)| PagedKvBlockMut {
                id: *id,
                generation: *generation,
                immutable: false,
                k,
                v,
            })
            .collect()
    }

    fn views_ref(&self) -> Vec<PagedKvBlockRef<'_>> {
        self.entries
            .iter()
            .map(|(id, generation, k, v)| PagedKvBlockRef {
                id: *id,
                generation: *generation,
                immutable: false,
                k,
                v,
            })
            .collect()
    }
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
    let block_tokens = 2u32;
    let layout =
        PagedKvLayout::new(format, n_layer, n_kv_head, head_dim, head_dim, block_tokens).unwrap();
    let started = Instant::now();

    let mut baseline = Context::open(model, &options(flash, dtype)).expect("baseline context");
    let prompt_logits = decode_last_logits(&mut baseline, vocab, prompt, 0);
    let next = argmax(&prompt_logits);
    let baseline_next = decode_last_logits(&mut baseline, vocab, &[next], prompt.len() as u32);

    let mut source = Context::open(model, &options(flash, dtype)).expect("source context");
    decode_last_logits(&mut source, vocab, prompt, 0);
    let source_id = source.lifetime_state().unwrap().context_id;
    let block_count = (prompt.len() as u32).div_ceil(block_tokens);
    let ids: Vec<u64> = (0..block_count).map(|index| 1000 + index as u64).collect();
    let id_types: Vec<PagedKvBlockId> = ids.iter().map(|&id| PagedKvBlockId::new(id)).collect();
    let source_table = PagedKvBlockTable::new(
        source_id,
        0,
        17,
        block_tokens,
        prompt.len() as u32,
        &id_types,
    )
    .unwrap();
    let mut blocks = Blocks::new(&ids, 17, &layout);
    let export_report = {
        let mut views = blocks.views_mut();
        source
            .export_paged_kv(0, &layout, &source_table, &mut views)
            .expect("native export to paged blocks")
    };

    let mut restored = Context::open(model, &options(flash, dtype)).expect("restored context");
    let restored_id = restored.lifetime_state().unwrap().context_id;
    let restored_table = PagedKvBlockTable::new(
        restored_id,
        0,
        17,
        block_tokens,
        prompt.len() as u32,
        &id_types,
    )
    .unwrap();
    let import_report = {
        let refs = blocks.views_ref();
        restored
            .import_paged_kv(0, &layout, &restored_table, &refs)
            .expect("native import from paged blocks")
    };
    let restored_next = decode_last_logits(&mut restored, vocab, &[next], prompt.len() as u32);
    let diff = max_abs_diff(&baseline_next, &restored_next);
    assert!(
        diff <= 1e-5,
        "{label}: restored paged KV changed next-token logits: max abs diff {diff}"
    );
    assert_eq!(argmax(&baseline_next), argmax(&restored_next));
    let next_text = tokenizer
        .token_text(argmax(&restored_next))
        .unwrap_or_else(|_| "<unprintable>".to_string());
    let elapsed_ms = started.elapsed().as_millis();
    println!(
        "paged_kv_real {label}: prompt_tokens={} next_token={} next_text={:?} max_abs_diff={:.9} v_transposed={} export_bytes={} import_bytes={} source_blocks={} restored_blocks={} elapsed_ms={}",
        prompt.len(),
        next,
        next_text,
        diff,
        export_report.native_v_transposed,
        export_report.bytes_k + export_report.bytes_v,
        import_report.bytes_k + import_report.bytes_v,
        export_report.block_count,
        import_report.block_count,
        elapsed_ms
    );
    format!(
        "{{\"label\":\"{label}\",\"format\":\"{}\",\"flash_attention\":{},\"prompt_tokens\":{},\"next_token\":{},\"max_abs_diff\":{:.9},\"native_v_transposed\":{},\"export_bytes\":{},\"import_bytes\":{},\"block_tokens\":{},\"blocks\":{},\"elapsed_ms\":{},\"native_attention_consumed\":false}}",
        format.name(),
        flash == FlashAttnType::Enabled,
        prompt.len(),
        next,
        diff,
        export_report.native_v_transposed,
        export_report.bytes_k + export_report.bytes_v,
        import_report.bytes_k + import_report.bytes_v,
        block_tokens,
        export_report.block_count,
        elapsed_ms
    )
}

#[test]
#[ignore = "requires FORGE_PAGED_KV_MODEL=<local standard-attention GGUF>; opt-in real-model paged-KV bridge validation"]
fn real_model_paged_kv_roundtrip_matches_contiguous_baseline() {
    set_log_quiet(true);
    let path = model_path();
    let mut model_options = ModelOptions::default().without_cpu_weight_repacking();
    model_options.load_mode = ModelLoadMode::MmapNoPrefetch;
    let model = Model::load_with_options(&path, &model_options).expect("load real model");
    let tokenizer = Tokenizer::open(&model).expect("tokenizer");
    let prompt = tokenizer
        .encode(
            "The capital of France is",
            &forge_core::EncodeOptions::default(),
        )
        .expect("encode prompt");
    assert!(prompt.len() >= 2, "prompt needs multiple tokens");
    let enabled = run_case(
        &model,
        &prompt,
        &tokenizer,
        FlashAttnType::Enabled,
        DType::F16,
        "flash-f16",
    );
    let disabled = run_case(
        &model,
        &prompt,
        &tokenizer,
        FlashAttnType::Disabled,
        DType::F32,
        "noflash-f32",
    );
    if let Some(out) = std::env::var_os("FORGE_PAGED_KV_EVIDENCE_OUT") {
        let model_path = path
            .to_string_lossy()
            .replace('\\', "\\\\")
            .replace('"', "\\\"");
        let evidence = format!(
            "{{\"schema_version\":1,\"model\":\"{}\",\"backend\":\"CPU\",\"prompt\":\"The capital of France is\",\"cases\":[{},{}],\"note\":\"Explicit host copy/repack bridge; native attention still consumes the internal contiguous KV cache and does not read external paged blocks.\"}}\n",
            model_path, enabled, disabled
        );
        std::fs::write(out, evidence).expect("write evidence JSON");
    }
}
