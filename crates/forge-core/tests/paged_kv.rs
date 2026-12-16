//! Deterministic integration tests for the R11.6 paged-KV boundary.
//!
//! These tests prove the explicit native sequence-state copy/repack bridge
//! using the committed tiny-llama fixture. They do not claim native
//! PagedAttention: native attention still consumes its internal contiguous KV
//! cache and the bridge copies between native state and caller-owned host
//! blocks.

mod support;

use forge_core::model::set_log_quiet;
use forge_core::{
    BatchBuilder, Context, ContextOptions, DType, FlashAttnType, Model, PagedKvBlockId,
    PagedKvBlockMut, PagedKvBlockRef, PagedKvBlockTable, PagedKvError, PagedKvFormat,
    PagedKvLayout, PAGED_KV_CONTRACT_VERSION,
};
use std::path::PathBuf;

fn fixture() -> PathBuf {
    support::fixture_path("FORGE_TEST_MODEL", support::TINY_LLAMA)
}

fn options(flash: FlashAttnType, dtype: DType) -> ContextOptions {
    let mut options = ContextOptions::default();
    options.n_ctx = 64;
    options.n_threads = 1;
    options.n_batch = 16;
    options.n_ubatch = 16;
    options.n_seq_max = 1;
    options.flash_attn = flash;
    options.type_k = dtype;
    options.type_v = dtype;
    options
}

fn layout_for(model: &Model, format: PagedKvFormat, block_tokens: u32) -> PagedKvLayout {
    let n_layer = model.n_layer().unwrap();
    let n_kv_head = model.n_head_kv().unwrap();
    let n_head = model.n_head().unwrap();
    let head_dim = model.n_embd().unwrap() / n_head;
    PagedKvLayout::new(format, n_layer, n_kv_head, head_dim, head_dim, block_tokens).unwrap()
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
        .expect("last logits")
        .values()
        .to_vec()
}

fn max_abs_diff(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

fn assert_logits_match(left: &[f32], right: &[f32]) {
    let diff = max_abs_diff(left, right);
    assert!(
        diff <= 1e-5,
        "restored native KV changed logits: max abs diff {diff}"
    );
}

struct TestBlock {
    id: PagedKvBlockId,
    generation: u64,
    immutable: bool,
    k: Vec<u8>,
    v: Vec<u8>,
}

struct TestBlocks {
    blocks: Vec<TestBlock>,
}

impl TestBlocks {
    fn new(ids: &[u64], generation: u64, layout: &PagedKvLayout) -> Self {
        Self {
            blocks: ids
                .iter()
                .map(|&raw| TestBlock {
                    id: PagedKvBlockId::new(raw),
                    generation,
                    immutable: false,
                    k: vec![0xAB; layout.block_bytes_k()],
                    v: vec![0xCD; layout.block_bytes_v()],
                })
                .collect(),
        }
    }

    fn views_mut(&mut self) -> Vec<PagedKvBlockMut<'_>> {
        self.blocks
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
        self.blocks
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

fn run_roundtrip(flash: FlashAttnType, dtype: DType) {
    set_log_quiet(true);
    let path = fixture();
    let model = Model::load(&path).expect("fixture model");
    let vocab = model.vocab_size().unwrap();
    let format = PagedKvFormat::from_dtype(dtype).unwrap();
    let layout = layout_for(&model, format, 2);
    let prompt = [1u32, 5, 6];
    let next = 7u32;

    let mut baseline = Context::open(&model, &options(flash, dtype)).expect("baseline context");
    decode_last_logits(&mut baseline, vocab, &prompt, 0);
    let baseline_next = decode_last_logits(&mut baseline, vocab, &[next], prompt.len() as u32);

    let mut source = Context::open(&model, &options(flash, dtype)).expect("source context");
    decode_last_logits(&mut source, vocab, &prompt, 0);
    let source_id = source.lifetime_state().unwrap().context_id;
    let table = PagedKvBlockTable::new(
        source_id,
        0,
        11,
        2,
        prompt.len() as u32,
        &[PagedKvBlockId::new(100), PagedKvBlockId::new(101)],
    )
    .unwrap();
    let mut blocks = TestBlocks::new(&[100, 101], 11, &layout);
    let report = {
        let mut views = blocks.views_mut();
        source
            .export_paged_kv(0, &layout, &table, &mut views)
            .expect("export")
    };
    assert_eq!(report.token_count, 3);
    assert_eq!(report.first_position, Some(0));
    assert_eq!(report.last_position, Some(2));
    assert_eq!(report.layer_count, layout.n_layer());
    assert_eq!(report.block_count, 2);
    assert_eq!(
        report.bytes_k,
        3 * layout.n_layer() as u64 * layout.row_bytes_k() as u64
    );
    assert_eq!(
        report.bytes_v,
        3 * layout.n_layer() as u64 * layout.row_bytes_v() as u64
    );
    assert_eq!(report.native_v_transposed, flash == FlashAttnType::Disabled);
    assert!(!report.native_attention_consumed);
    assert!(report.completion.synchronized);
    assert_eq!(report.table_generation, 11);

    // Unused layer-0 slot 1 in the final partial block must remain untouched.
    let last_block = &blocks.blocks[1];
    let unused_k_offset = layout.row_bytes_k();
    let unused_v_offset = layout.row_bytes_v();
    assert!(
        last_block.k[unused_k_offset..unused_k_offset + layout.row_bytes_k()]
            .iter()
            .all(|byte| *byte == 0xAB)
    );
    assert!(
        last_block.v[unused_v_offset..unused_v_offset + layout.row_bytes_v()]
            .iter()
            .all(|byte| *byte == 0xCD)
    );
    // Used slots must have been overwritten.
    assert!(blocks.blocks[0].k[..layout.row_bytes_k()]
        .iter()
        .any(|byte| *byte != 0xAB));
    assert!(blocks.blocks[0].v[..layout.row_bytes_v()]
        .iter()
        .any(|byte| *byte != 0xCD));

    let mut restored = Context::open(&model, &options(flash, dtype)).expect("restored context");
    let restored_id = restored.lifetime_state().unwrap().context_id;
    let restored_table = PagedKvBlockTable::new(
        restored_id,
        0,
        22,
        2,
        prompt.len() as u32,
        &[PagedKvBlockId::new(100), PagedKvBlockId::new(101)],
    )
    .unwrap();
    for block in &mut blocks.blocks {
        block.generation = 22;
    }
    let imported = {
        let refs = blocks.views_ref();
        restored
            .import_paged_kv(0, &layout, &restored_table, &refs)
            .expect("import")
    };
    assert_eq!(imported.token_count, 3);
    assert_eq!(imported.native_v_transposed, report.native_v_transposed);
    assert!(imported.completion.synchronized);
    let observation = restored.observe_paged_kv(0).expect("observe");
    assert_eq!(observation.pos_min, Some(0));
    assert_eq!(observation.pos_max, Some(2));
    assert_eq!(observation.committed_tokens, 3);
    assert!(!observation.native_attention_paged);
    assert_eq!(observation.retained_external_blocks, 0);

    let restored_next = decode_last_logits(&mut restored, vocab, &[next], prompt.len() as u32);
    assert_logits_match(&baseline_next, &restored_next);
    let after = restored.observe_paged_kv(0).expect("observe after decode");
    assert_eq!(after.pos_min, Some(0));
    assert_eq!(after.pos_max, Some(3));
}

#[test]
fn paged_kv_roundtrip_matches_contiguous_native_baseline_with_flash_attention() {
    run_roundtrip(FlashAttnType::Enabled, DType::F16);
}

#[test]
fn paged_kv_roundtrip_matches_contiguous_native_baseline_with_transposed_v_cache() {
    run_roundtrip(FlashAttnType::Disabled, DType::F32);
}

#[test]
fn paged_kv_truncate_and_reappend_matches_native_truncation() {
    set_log_quiet(true);
    let path = fixture();
    let model = Model::load(&path).expect("fixture model");
    let vocab = model.vocab_size().unwrap();
    let format = PagedKvFormat::F16;
    let layout = layout_for(&model, format, 2);
    let flash = FlashAttnType::Enabled;
    let dtype = DType::F16;
    let tokens = [1u32, 5, 6, 7];
    let continuation = 9u32;

    let mut baseline = Context::open(&model, &options(flash, dtype)).expect("baseline");
    decode_last_logits(&mut baseline, vocab, &tokens, 0);
    {
        let mut memory = baseline.memory().expect("memory");
        memory.remove_range(0, 2, None).expect("truncate");
    }
    let expected = decode_last_logits(&mut baseline, vocab, &[continuation], 2);

    let mut source = Context::open(&model, &options(flash, dtype)).expect("source");
    decode_last_logits(&mut source, vocab, &tokens, 0);
    {
        let mut memory = source.memory().expect("memory");
        memory.remove_range(0, 2, None).expect("truncate");
    }
    let observation = source.observe_paged_kv(0).expect("observe truncated");
    assert_eq!(observation.committed_tokens, 2);
    let source_id = source.lifetime_state().unwrap().context_id;
    let table = PagedKvBlockTable::new(source_id, 0, 5, 2, 2, &[PagedKvBlockId::new(200)]).unwrap();
    let mut blocks = TestBlocks::new(&[200], 5, &layout);
    {
        let mut views = blocks.views_mut();
        let report = source
            .export_paged_kv(0, &layout, &table, &mut views)
            .expect("export truncated");
        assert_eq!(report.token_count, 2);
        assert_eq!(report.block_count, 1);
    }

    let mut restored = Context::open(&model, &options(flash, dtype)).expect("restored");
    let restored_id = restored.lifetime_state().unwrap().context_id;
    let restored_table =
        PagedKvBlockTable::new(restored_id, 0, 5, 2, 2, &[PagedKvBlockId::new(200)]).unwrap();
    {
        let refs = blocks.views_ref();
        restored
            .import_paged_kv(0, &layout, &restored_table, &refs)
            .expect("import truncated");
    }
    let actual = decode_last_logits(&mut restored, vocab, &[continuation], 2);
    assert_logits_match(&expected, &actual);
}

#[test]
fn paged_kv_validation_has_no_partial_writes_and_requires_cow() {
    set_log_quiet(true);
    let path = fixture();
    let model = Model::load(&path).expect("fixture model");
    let vocab = model.vocab_size().unwrap();
    let format = PagedKvFormat::F16;
    let layout = layout_for(&model, format, 2);
    let flash = FlashAttnType::Enabled;
    let dtype = DType::F16;
    let mut context = Context::open(&model, &options(flash, dtype)).expect("context");
    decode_last_logits(&mut context, vocab, &[1, 5, 6], 0);
    let context_id = context.lifetime_state().unwrap().context_id;

    let table = PagedKvBlockTable::new(
        context_id,
        0,
        7,
        2,
        3,
        &[PagedKvBlockId::new(300), PagedKvBlockId::new(301)],
    )
    .unwrap();
    let mut blocks = TestBlocks::new(&[300, 301], 7, &layout);

    // Context mismatch before any writes.
    let wrong_context = PagedKvBlockTable::new(
        context_id.wrapping_add(1),
        0,
        7,
        2,
        3,
        &[PagedKvBlockId::new(300), PagedKvBlockId::new(301)],
    )
    .unwrap();
    {
        let mut views = blocks.views_mut();
        assert_eq!(
            context.export_paged_kv(0, &layout, &wrong_context, &mut views),
            Err(PagedKvError::ContextMismatch {
                expected: context_id,
                actual: context_id.wrapping_add(1),
            })
        );
    }
    assert!(blocks.blocks[0].k.iter().all(|byte| *byte == 0xAB));

    // Sequence mismatch.
    let wrong_sequence = PagedKvBlockTable::new(
        context_id,
        1,
        7,
        2,
        3,
        &[PagedKvBlockId::new(300), PagedKvBlockId::new(301)],
    )
    .unwrap();
    {
        let mut views = blocks.views_mut();
        assert_eq!(
            context.export_paged_kv(0, &layout, &wrong_sequence, &mut views),
            Err(PagedKvError::SequenceMismatch {
                expected: 0,
                actual: 1,
            })
        );
    }

    // Missing block.
    let only_one = TestBlocks {
        blocks: vec![TestBlock {
            id: PagedKvBlockId::new(300),
            generation: 7,
            immutable: false,
            k: vec![0xAB; layout.block_bytes_k()],
            v: vec![0xCD; layout.block_bytes_v()],
        }],
    };
    let mut only_one = only_one;
    {
        let mut views = only_one.views_mut();
        assert_eq!(
            context.export_paged_kv(0, &layout, &table, &mut views),
            Err(PagedKvError::MissingBlock(PagedKvBlockId::new(301)))
        );
    }

    // Stale generation.
    blocks.blocks[0].generation = 6;
    {
        let mut views = blocks.views_mut();
        assert_eq!(
            context.export_paged_kv(0, &layout, &table, &mut views),
            Err(PagedKvError::StaleGeneration {
                expected: 7,
                actual: 6,
            })
        );
    }
    blocks.blocks[0].generation = 7;

    // Wrong block size.
    blocks.blocks[1].v.pop();
    {
        let mut views = blocks.views_mut();
        assert_eq!(
            context.export_paged_kv(0, &layout, &table, &mut views),
            Err(PagedKvError::BlockSize {
                block: PagedKvBlockId::new(301),
                side: "V",
                expected: layout.block_bytes_v(),
                actual: layout.block_bytes_v() - 1,
            })
        );
    }
    blocks.blocks[1].v.push(0xCD);

    // Immutable shared block requires copy-on-write and is not mutated.
    blocks.blocks[0].immutable = true;
    {
        let mut views = blocks.views_mut();
        assert_eq!(
            context.export_paged_kv(0, &layout, &table, &mut views),
            Err(PagedKvError::CopyOnWriteRequired(PagedKvBlockId::new(300)))
        );
    }
    assert!(blocks.blocks[0].k.iter().all(|byte| *byte == 0xAB));
    assert!(blocks.blocks[0].v.iter().all(|byte| *byte == 0xCD));

    // COW into a fresh writable block works while the shared block stays intact.
    let cow_table = PagedKvBlockTable::new(
        context_id,
        0,
        7,
        2,
        3,
        &[PagedKvBlockId::new(302), PagedKvBlockId::new(301)],
    )
    .unwrap();
    let mut cow_blocks = TestBlocks::new(&[302, 301], 7, &layout);
    {
        let mut views = cow_blocks.views_mut();
        context
            .export_paged_kv(0, &layout, &cow_table, &mut views)
            .expect("COW export");
    }
    assert!(blocks.blocks[0].k.iter().all(|byte| *byte == 0xAB));

    // Position/count mismatch: table has 2 tokens while native has 3.
    let short_table =
        PagedKvBlockTable::new(context_id, 0, 7, 2, 2, &[PagedKvBlockId::new(300)]).unwrap();
    let mut untouched = TestBlocks::new(&[300], 7, &layout);
    {
        let mut views = untouched.views_mut();
        assert!(matches!(
            context.export_paged_kv(0, &layout, &short_table, &mut views),
            Err(PagedKvError::PositionMismatch(_))
        ));
    }
    assert!(untouched.blocks[0].k.iter().all(|byte| *byte == 0xAB));

    // Duplicate supplied block ids are rejected.
    let mut duplicate_views_source = TestBlocks::new(&[300, 300], 7, &layout);
    {
        let mut views = duplicate_views_source.views_mut();
        assert_eq!(
            context.export_paged_kv(0, &layout, &table, &mut views),
            Err(PagedKvError::DuplicateBlock(PagedKvBlockId::new(300)))
        );
    }
    let _ = duplicate_views_source;
}

#[test]
fn paged_kv_import_validation_preserves_existing_native_state() {
    set_log_quiet(true);
    let path = fixture();
    let model = Model::load(&path).expect("fixture model");
    let vocab = model.vocab_size().unwrap();
    let format = PagedKvFormat::F16;
    let layout = layout_for(&model, format, 2);
    let flash = FlashAttnType::Enabled;
    let dtype = DType::F16;

    let mut destination = Context::open(&model, &options(flash, dtype)).expect("destination");
    decode_last_logits(&mut destination, vocab, &[1, 5], 0);
    let destination_id = destination.lifetime_state().unwrap().context_id;

    let mut source = Context::open(&model, &options(flash, dtype)).expect("source");
    decode_last_logits(&mut source, vocab, &[1, 2, 3], 0);
    let source_id = source.lifetime_state().unwrap().context_id;
    let source_table = PagedKvBlockTable::new(
        source_id,
        0,
        3,
        2,
        3,
        &[PagedKvBlockId::new(400), PagedKvBlockId::new(401)],
    )
    .unwrap();
    let mut blocks = TestBlocks::new(&[400, 401], 3, &layout);
    {
        let mut views = blocks.views_mut();
        source
            .export_paged_kv(0, &layout, &source_table, &mut views)
            .expect("export source");
    }

    let table = PagedKvBlockTable::new(
        destination_id,
        0,
        3,
        2,
        3,
        &[PagedKvBlockId::new(400), PagedKvBlockId::new(401)],
    )
    .unwrap();
    // Destination is non-empty: reject without touching its KV state.
    {
        let refs = blocks.views_ref();
        let error = destination
            .import_paged_kv(0, &layout, &table, &refs)
            .unwrap_err();
        assert_eq!(error, PagedKvError::DestinationNotEmpty(0));
    }
    let observation = destination.observe_paged_kv(0).unwrap();
    assert_eq!(observation.committed_tokens, 2);
    let actual_next = decode_last_logits(&mut destination, vocab, &[9], 2);
    assert!(actual_next.iter().all(|value| value.is_finite()));

    // Validation failures on an empty destination leave it empty.
    let mut empty = Context::open(&model, &options(flash, dtype)).expect("empty");
    let empty_id = empty.lifetime_state().unwrap().context_id;
    let empty_table = PagedKvBlockTable::new(
        empty_id,
        0,
        3,
        2,
        3,
        &[PagedKvBlockId::new(400), PagedKvBlockId::new(401)],
    )
    .unwrap();
    blocks.blocks[0].generation = 4;
    {
        let refs = blocks.views_ref();
        assert_eq!(
            empty.import_paged_kv(0, &layout, &empty_table, &refs),
            Err(PagedKvError::StaleGeneration {
                expected: 3,
                actual: 4,
            })
        );
    }
    assert_eq!(empty.observe_paged_kv(0).unwrap().committed_tokens, 0);
    blocks.blocks[0].generation = 3;
    blocks.blocks[1].v.pop();
    {
        let refs = blocks.views_ref();
        assert!(matches!(
            empty.import_paged_kv(0, &layout, &empty_table, &refs),
            Err(PagedKvError::BlockSize { .. })
        ));
    }
    assert_eq!(empty.observe_paged_kv(0).unwrap().committed_tokens, 0);
    blocks.blocks[1].v.push(0xCD);

    // Topology mismatch is rejected before native mutation.
    let wrong_layout =
        PagedKvLayout::new(format, layout.n_layer() + 1, layout.n_kv_head(), 4, 4, 2).unwrap();
    {
        let refs = blocks.views_ref();
        assert!(matches!(
            empty.import_paged_kv(0, &wrong_layout, &empty_table, &refs),
            Err(PagedKvError::InvalidLayout(_))
        ));
    }
    assert_eq!(empty.observe_paged_kv(0).unwrap().committed_tokens, 0);
}

#[test]
fn paged_kv_bridge_requires_explicit_flash_attention_and_rejects_bad_sequence() {
    set_log_quiet(true);
    let path = fixture();
    let model = Model::load(&path).expect("fixture model");
    let layout = layout_for(&model, PagedKvFormat::F16, 2);
    let mut context = Context::open(&model, &ContextOptions::default()).expect("context");
    let id = context.lifetime_state().unwrap().context_id;
    let table = PagedKvBlockTable::new(id, 0, 1, 2, 0, &[]).unwrap();
    let mut blocks: Vec<PagedKvBlockMut<'_>> = Vec::new();
    assert!(matches!(
        context.export_paged_kv(0, &layout, &table, &mut blocks),
        Err(PagedKvError::Unsupported(_))
    ));
    let capabilities = context.paged_kv_capabilities();
    assert_eq!(capabilities.contract_version, PAGED_KV_CONTRACT_VERSION);
    assert!(!capabilities.native_attention_external_blocks);
    assert!(capabilities.explicit_host_copy_boundary);
    assert!(!capabilities.device_block_storage);
}

#[test]
fn paged_kv_empty_sequence_roundtrip_and_native_capacity_failure_recovery() {
    set_log_quiet(true);
    let path = fixture();
    let model = Model::load(&path).expect("fixture model");
    let vocab = model.vocab_size().unwrap();
    let format = PagedKvFormat::F16;
    let layout = layout_for(&model, format, 2);
    let flash = FlashAttnType::Enabled;
    let dtype = DType::F16;

    let mut empty = Context::open(&model, &options(flash, dtype)).expect("empty context");
    let empty_id = empty.lifetime_state().unwrap().context_id;
    let empty_table = PagedKvBlockTable::new(empty_id, 0, 1, 2, 0, &[]).unwrap();
    let mut no_blocks: Vec<PagedKvBlockMut<'_>> = Vec::new();
    let exported = empty
        .export_paged_kv(0, &layout, &empty_table, &mut no_blocks)
        .expect("empty export");
    assert_eq!(exported.token_count, 0);
    assert_eq!(exported.block_count, 0);
    assert_eq!(exported.bytes_k, 0);
    assert_eq!(exported.bytes_v, 0);
    assert!(!exported.native_attention_consumed);

    let mut restored = Context::open(&model, &options(flash, dtype)).expect("restored empty");
    let restored_id = restored.lifetime_state().unwrap().context_id;
    let restored_table = PagedKvBlockTable::new(restored_id, 0, 1, 2, 0, &[]).unwrap();
    let no_refs: Vec<PagedKvBlockRef<'_>> = Vec::new();
    let imported = restored
        .import_paged_kv(0, &layout, &restored_table, &no_refs)
        .expect("empty import");
    assert_eq!(imported.token_count, 0);
    assert_eq!(restored.observe_paged_kv(0).unwrap().committed_tokens, 0);
    let logits = decode_last_logits(&mut restored, vocab, &[1], 0);
    assert!(logits.iter().all(|value| value.is_finite()));

    // Native import capacity failure: destination remains empty and usable.
    let mut capacity_ctx = Context::open(&model, &options(flash, dtype)).expect("capacity context");
    let capacity_id = capacity_ctx.lifetime_state().unwrap().context_id;
    let capacity = capacity_ctx.n_ctx_seq().max(1);
    let token_count = capacity + 1;
    let too_big_layout =
        PagedKvLayout::new(format, layout.n_layer(), layout.n_kv_head(), 4, 4, capacity).unwrap();
    let big_table = PagedKvBlockTable::new(
        capacity_id,
        0,
        9,
        capacity,
        token_count,
        &[PagedKvBlockId::new(500), PagedKvBlockId::new(501)],
    )
    .unwrap();
    let big_blocks = TestBlocks::new(&[500, 501], 9, &too_big_layout);
    {
        let refs = big_blocks.views_ref();
        let error = capacity_ctx
            .import_paged_kv(0, &too_big_layout, &big_table, &refs)
            .unwrap_err();
        assert!(matches!(error, PagedKvError::Native(_)), "{error:?}");
    }
    let observation = capacity_ctx.observe_paged_kv(0).unwrap();
    assert_eq!(observation.committed_tokens, 0);
    // The context remains usable after the rejected import.
    let logits = decode_last_logits(&mut capacity_ctx, vocab, &[2], 0);
    assert!(logits.iter().all(|value| value.is_finite()));
}

#[test]
fn paged_kv_shared_immutable_prefix_blocks_restore_multiple_contexts() {
    set_log_quiet(true);
    let path = fixture();
    let model = Model::load(&path).expect("fixture model");
    let vocab = model.vocab_size().unwrap();
    let format = PagedKvFormat::F16;
    let layout = layout_for(&model, format, 2);
    let flash = FlashAttnType::Enabled;
    let dtype = DType::F16;
    let prompt = [1u32, 5, 6];
    let next = 7u32;

    let mut baseline = Context::open(&model, &options(flash, dtype)).expect("baseline");
    decode_last_logits(&mut baseline, vocab, &prompt, 0);
    let expected = decode_last_logits(&mut baseline, vocab, &[next], prompt.len() as u32);

    let mut source = Context::open(&model, &options(flash, dtype)).expect("source");
    decode_last_logits(&mut source, vocab, &prompt, 0);
    let source_id = source.lifetime_state().unwrap().context_id;
    let source_table = PagedKvBlockTable::new(
        source_id,
        0,
        5,
        2,
        prompt.len() as u32,
        &[PagedKvBlockId::new(600), PagedKvBlockId::new(601)],
    )
    .unwrap();
    let mut blocks = TestBlocks::new(&[600, 601], 5, &layout);
    {
        let mut views = blocks.views_mut();
        source
            .export_paged_kv(0, &layout, &source_table, &mut views)
            .expect("export shared prefix");
    }
    for block in &mut blocks.blocks {
        block.immutable = true;
    }
    let snapshot_k = blocks.blocks[0].k.clone();
    let snapshot_v = blocks.blocks[0].v.clone();

    let mut first = Context::open(&model, &options(flash, dtype)).expect("first consumer");
    let first_id = first.lifetime_state().unwrap().context_id;
    let first_table = PagedKvBlockTable::new(
        first_id,
        0,
        5,
        2,
        prompt.len() as u32,
        &[PagedKvBlockId::new(600), PagedKvBlockId::new(601)],
    )
    .unwrap();
    let mut second = Context::open(&model, &options(flash, dtype)).expect("second consumer");
    let second_id = second.lifetime_state().unwrap().context_id;
    let second_table = PagedKvBlockTable::new(
        second_id,
        0,
        5,
        2,
        prompt.len() as u32,
        &[PagedKvBlockId::new(600), PagedKvBlockId::new(601)],
    )
    .unwrap();
    {
        let refs = blocks.views_ref();
        first
            .import_paged_kv(0, &layout, &first_table, &refs)
            .expect("first shared import");
        second
            .import_paged_kv(0, &layout, &second_table, &refs)
            .expect("second shared import");
    }
    let first_next = decode_last_logits(&mut first, vocab, &[next], prompt.len() as u32);
    let second_next = decode_last_logits(&mut second, vocab, &[next], prompt.len() as u32);
    assert_logits_match(&expected, &first_next);
    assert_logits_match(&expected, &second_next);
    assert_eq!(blocks.blocks[0].k, snapshot_k);
    assert_eq!(blocks.blocks[0].v, snapshot_v);
    assert!(blocks.blocks.iter().all(|block| block.immutable));
}
