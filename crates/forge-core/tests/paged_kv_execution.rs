//! Deterministic integration tests for R11.7 native external paged-KV execution.
//!
//! These tests prove that the patched native CPU attention graph stores K/V
//! directly into caller-supplied host blocks and reads them through the bound
//! per-sequence block table. They compare paged execution against the ordinary
//! contiguous native path on the committed tiny-llama and tiny-gptneox
//! fixtures across block boundaries, incremental decode, multiple sequences,
//! shared prefix/COW, truncation, failure recovery and lifecycle validation.

mod support;

use forge_core::model::set_log_quiet;
use forge_core::{
    BatchBuilder, Context, ContextOptions, DType, FlashAttnType, Model, PagedKvBlockId,
    PagedKvError, PagedKvExecutionBlock, PagedKvFormat, PagedKvHostBytes, PagedKvLayout,
};
use std::path::{Path, PathBuf};

fn fixture() -> PathBuf {
    support::fixture_path("FORGE_TEST_MODEL", support::TINY_LLAMA)
}

fn options(flash: FlashAttnType, dtype: DType, paged: bool, n_seq_max: u32) -> ContextOptions {
    let mut options = ContextOptions::default();
    options.n_ctx = 64;
    options.n_threads = 1;
    options.n_batch = 16;
    options.n_ubatch = 16;
    options.n_seq_max = n_seq_max;
    options.flash_attn = flash;
    options.type_k = dtype;
    options.type_v = dtype;
    options.paged_kv = paged;
    options
}

fn layout_for(model: &Model, format: PagedKvFormat, block_tokens: u32) -> PagedKvLayout {
    let n_layer = model.n_layer().unwrap();
    let n_kv_head = model.n_head_kv().unwrap();
    let n_head = model.n_head().unwrap();
    let head_dim = model.n_embd().unwrap() / n_head;
    PagedKvLayout::new(format, n_layer, n_kv_head, head_dim, head_dim, block_tokens).unwrap()
}

fn decode_tokens(
    context: &mut Context,
    vocab: u32,
    sequence: u32,
    tokens: &[u32],
    start_position: u32,
) {
    let mut builder = BatchBuilder::new(vocab);
    for (index, &token) in tokens.iter().enumerate() {
        builder
            .push_on_sequences(
                token,
                start_position + index as u32,
                &[sequence],
                index + 1 == tokens.len(),
            )
            .expect("push token");
    }
    context
        .decode(&builder.build().expect("batch"))
        .expect("decode");
}

fn last_logits(
    context: &mut Context,
    vocab: u32,
    sequence: u32,
    tokens: &[u32],
    start_position: u32,
) -> Vec<f32> {
    decode_tokens(context, vocab, sequence, tokens, start_position);
    context
        .logits((tokens.len() - 1) as u32)
        .expect("logits")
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

fn blocks_for(
    ids: &[u64],
    generation: u64,
    layout: &PagedKvLayout,
    immutable: bool,
) -> Vec<PagedKvExecutionBlock> {
    ids.iter()
        .map(|&raw| {
            PagedKvExecutionBlock::zeroed(PagedKvBlockId::new(raw), generation, immutable, layout)
                .unwrap()
        })
        .collect()
}

fn open_paged(
    model: &Model,
    flash: FlashAttnType,
    dtype: DType,
    n_seq_max: u32,
    layout: &PagedKvLayout,
) -> Context {
    let mut context =
        Context::open(model, &options(flash, dtype, true, n_seq_max)).expect("open paged context");
    assert!(context.paged_kv_enabled());
    let state = context
        .paged_kv_configure(layout)
        .expect("configure paged KV");
    assert!(state.native_attention_paged);
    assert_eq!(state.block_tokens, layout.block_tokens());
    assert_eq!(state.n_layer, layout.n_layer());
    assert_eq!(state.n_head_kv, layout.n_kv_head());
    assert_eq!(state.head_dim_k, layout.head_dim_k());
    assert_eq!(state.head_dim_v, layout.head_dim_v());
    assert_eq!(state.format_k, layout.format());
    assert_eq!(state.format_v, layout.format());
    context
}

fn bind_sequence(
    context: &mut Context,
    sequence: u32,
    generation: u64,
    expected: u64,
    ids: &[PagedKvBlockId],
    committed: u32,
) {
    context
        .paged_kv_set_sequence(sequence, generation, expected, ids, committed)
        .unwrap_or_else(|error| panic!("bind sequence {sequence}: {error}"));
}

fn run_parity_case_at(path: &Path, flash: FlashAttnType, dtype: DType) {
    set_log_quiet(true);
    let model = Model::load(path).expect("fixture model");
    let vocab = model.vocab_size().unwrap();
    let format = PagedKvFormat::from_dtype(dtype).expect("format");
    let layout = layout_for(&model, format, 2);

    let mut baseline = Context::open(&model, &options(flash, dtype, false, 1)).unwrap();
    let baseline_prompt = last_logits(&mut baseline, vocab, 0, &[1, 5, 6], 0);
    let baseline_next = last_logits(&mut baseline, vocab, 0, &[7], 3);

    let mut paged = open_paged(&model, flash, dtype, 1, &layout);
    let ids = [PagedKvBlockId::new(100), PagedKvBlockId::new(101)];
    paged
        .paged_kv_register_blocks(blocks_for(&[100, 101], 7, &layout, false))
        .unwrap();
    bind_sequence(&mut paged, 0, 1, 0, &ids, 0);

    let paged_prompt = last_logits(&mut paged, vocab, 0, &[1, 5, 6], 0);
    paged.synchronize();
    let state = paged.paged_kv_execution_state().unwrap();
    assert_eq!(state.registered_blocks, 2);
    assert_eq!(state.active_sequences, 1);
    assert_eq!(
        state.total_token_writes,
        3 * model.n_layer().unwrap() as u64
    );
    assert!(state.total_block_reads > 0);
    assert_eq!(state.last_table_generation, 1);
    let info = paged.paged_kv_sequence_info(0).unwrap();
    assert_eq!(info.generation, 1);
    assert_eq!(info.committed_tokens, 3);
    assert_eq!(info.capacity_tokens, 4);
    assert_eq!(info.n_blocks, 2);

    // External host buffers were written directly by the native CPU store op.
    let block0 = paged.paged_kv_copy_block(ids[0]).unwrap();
    assert!(block0.k.as_slice().iter().any(|&byte| byte != 0));
    assert!(block0.v.as_slice().iter().any(|&byte| byte != 0));
    // Partial final block slot 1 is still untouched (zero) for block 101.
    let block1 = paged.paged_kv_copy_block(ids[1]).unwrap();
    let row_k = layout.row_bytes_k();
    let row_v = layout.row_bytes_v();
    let layer_k = layout.block_tokens() as usize * row_k;
    let layer_v = layout.block_tokens() as usize * row_v;
    for layer in 0..layout.n_layer() as usize {
        let k_start = layer * layer_k + row_k;
        let v_start = layer * layer_v + row_v;
        assert!(block1.k.as_slice()[k_start..k_start + row_k]
            .iter()
            .all(|&b| b == 0));
        assert!(block1.v.as_slice()[v_start..v_start + row_v]
            .iter()
            .all(|&b| b == 0));
    }

    let paged_next = last_logits(&mut paged, vocab, 0, &[7], 3);
    paged.synchronize();
    let state_after = paged.paged_kv_execution_state().unwrap();
    assert_eq!(
        state_after.total_token_writes,
        4 * model.n_layer().unwrap() as u64
    );
    assert!(state_after.total_block_reads > state.total_block_reads);

    let tolerance = match dtype {
        DType::F32 => 1e-5,
        DType::F16 => 2e-4,
        DType::BF16 => 5e-3,
        _ => unreachable!(),
    };
    let diff_prompt = max_abs_diff(&baseline_prompt, &paged_prompt);
    let diff_next = max_abs_diff(&baseline_next, &paged_next);
    assert!(
        diff_prompt <= tolerance,
        "prompt parity failed for {flash:?}/{dtype:?}: max diff {diff_prompt} > {tolerance}"
    );
    assert!(
        diff_next <= tolerance,
        "incremental parity failed for {flash:?}/{dtype:?}: max diff {diff_next} > {tolerance}"
    );
}

fn run_parity_case(flash: FlashAttnType, dtype: DType) {
    run_parity_case_at(&fixture(), flash, dtype);
}

#[test]
fn native_paged_matches_contiguous_f32_f16_bf16() {
    for flash in [FlashAttnType::Disabled, FlashAttnType::Enabled] {
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            run_parity_case(flash, dtype);
        }
    }
}

#[test]
fn gptneox_paged_matches_contiguous_f32_f16_bf16() {
    let path = support::fixture_path("FORGE_TEST_MODEL_GPTNEOX", support::TINY_GPTNEOX);
    for flash in [FlashAttnType::Disabled, FlashAttnType::Enabled] {
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            run_parity_case_at(&path, flash, dtype);
        }
    }
}

#[test]
fn multiple_block_boundaries_and_partial_final_block() {
    set_log_quiet(true);
    let model = Model::load(&fixture()).unwrap();
    let vocab = model.vocab_size().unwrap();
    let layout = layout_for(&model, PagedKvFormat::F32, 3);
    let prompt = [1u32, 5, 6, 7, 8, 9, 10];

    let mut baseline = Context::open(
        &model,
        &options(FlashAttnType::Disabled, DType::F32, false, 1),
    )
    .unwrap();
    let expected_prompt = last_logits(&mut baseline, vocab, 0, &prompt, 0);
    let expected_next = last_logits(&mut baseline, vocab, 0, &[11], prompt.len() as u32);

    let mut paged = open_paged(&model, FlashAttnType::Disabled, DType::F32, 1, &layout);
    // Three blocks with capacity 9 tokens; the final block is partial at 7 tokens.
    paged
        .paged_kv_register_blocks(blocks_for(&[10, 11, 12], 3, &layout, false))
        .unwrap();
    let ids = [
        PagedKvBlockId::new(10),
        PagedKvBlockId::new(11),
        PagedKvBlockId::new(12),
    ];
    bind_sequence(&mut paged, 0, 1, 0, &ids, 0);

    let _ = last_logits(&mut paged, vocab, 0, &prompt[..4], 0);
    let got_prompt = last_logits(&mut paged, vocab, 0, &prompt[4..], 4);
    let got_next = last_logits(&mut paged, vocab, 0, &[11], prompt.len() as u32);
    paged.synchronize();
    assert!(max_abs_diff(&expected_prompt, &got_prompt) <= 1e-5);
    assert!(max_abs_diff(&expected_next, &got_next) <= 1e-5);
    let state = paged.paged_kv_execution_state().unwrap();
    assert_eq!(
        state.total_token_writes,
        (prompt.len() as u64 + 1) * model.n_layer().unwrap() as u64
    );
    assert!(state.total_block_reads > 0);
    // Unused slot 0 of the final block must remain untouched after 8 tokens
    // (blocks are 3 slots; block 12 holds token 6 at slot 0, token 7 at slot 1).
    let block12 = paged.paged_kv_copy_block(PagedKvBlockId::new(12)).unwrap();
    let row_k = layout.row_bytes_k();
    let row_v = layout.row_bytes_v();
    let slot2_k = 2 * row_k;
    let slot2_v = 2 * row_v;
    assert!(block12.k.as_slice()[slot2_k..slot2_k + row_k]
        .iter()
        .all(|&b| b == 0));
    assert!(block12.v.as_slice()[slot2_v..slot2_v + row_v]
        .iter()
        .all(|&b| b == 0));
}

#[test]
fn multiple_sequences_different_block_tables() {
    set_log_quiet(true);
    let model = Model::load(&fixture()).unwrap();
    let vocab = model.vocab_size().unwrap();
    let layout = layout_for(&model, PagedKvFormat::F32, 2);

    let mut base0 = Context::open(
        &model,
        &options(FlashAttnType::Disabled, DType::F32, false, 1),
    )
    .unwrap();
    let expected0 = last_logits(&mut base0, vocab, 0, &[1, 5, 6], 0);
    let mut base1 = Context::open(
        &model,
        &options(FlashAttnType::Disabled, DType::F32, false, 1),
    )
    .unwrap();
    let expected1 = last_logits(&mut base1, vocab, 0, &[2, 7, 8, 9], 0);

    let mut paged = open_paged(&model, FlashAttnType::Disabled, DType::F32, 2, &layout);
    paged
        .paged_kv_register_blocks(blocks_for(&[100, 101, 200, 201], 9, &layout, false))
        .unwrap();
    let ids0 = [PagedKvBlockId::new(100), PagedKvBlockId::new(101)];
    let ids1 = [PagedKvBlockId::new(200), PagedKvBlockId::new(201)];
    bind_sequence(&mut paged, 0, 1, 0, &ids0, 0);
    bind_sequence(&mut paged, 1, 1, 0, &ids1, 0);

    let got0 = last_logits(&mut paged, vocab, 0, &[1, 5, 6], 0);
    let got1 = last_logits(&mut paged, vocab, 1, &[2, 7, 8, 9], 0);
    paged.synchronize();
    assert!(max_abs_diff(&expected0, &got0) <= 1e-5);
    assert!(max_abs_diff(&expected1, &got1) <= 1e-5);
    let state = paged.paged_kv_execution_state().unwrap();
    assert_eq!(state.registered_blocks, 4);
    assert_eq!(state.active_sequences, 2);
    assert_eq!(
        state.total_token_writes,
        7 * model.n_layer().unwrap() as u64
    );
    assert_eq!(paged.paged_kv_sequence_info(0).unwrap().committed_tokens, 3);
    assert_eq!(paged.paged_kv_sequence_info(1).unwrap().committed_tokens, 4);
}

#[test]
fn multi_sequence_mixed_batch_matches_contiguous() {
    set_log_quiet(true);
    let model = Model::load(&fixture()).unwrap();
    let vocab = model.vocab_size().unwrap();
    let layout = layout_for(&model, PagedKvFormat::F32, 2);
    let seq_tokens: [&[u32]; 3] = [&[1, 5, 6], &[2], &[3, 7]];
    let next_tokens = [8u32, 4, 9];

    // Per-sequence contiguous baselines: every token output for the mixed
    // prefill batch, then one continuation token per sequence.
    let mut expected = vec![Vec::new(); seq_tokens.len()];
    let mut next_expected = Vec::with_capacity(seq_tokens.len());
    for (index, tokens) in seq_tokens.iter().enumerate() {
        let mut baseline = Context::open(
            &model,
            &options(FlashAttnType::Disabled, DType::F32, false, 1),
        )
        .unwrap();
        let mut rows = Vec::with_capacity(tokens.len());
        for (position, &token) in tokens.iter().enumerate() {
            let mut builder = BatchBuilder::new(vocab);
            builder.push(token, position as u32, true).unwrap();
            baseline.decode(&builder.build().unwrap()).unwrap();
            rows.push(baseline.logits(0).unwrap().values().to_vec());
        }
        expected[index] = rows;
        let mut builder = BatchBuilder::new(vocab);
        builder
            .push(next_tokens[index], tokens.len() as u32, true)
            .unwrap();
        baseline.decode(&builder.build().unwrap()).unwrap();
        next_expected.push(baseline.logits(0).unwrap().values().to_vec());
    }

    for unified in [false, true] {
        let mut context_options = options(FlashAttnType::Disabled, DType::F32, true, 3);
        context_options.kv_unified = unified;
        let mut paged = Context::open(&model, &context_options).unwrap();
        paged.paged_kv_configure(&layout).unwrap();
        paged
            .paged_kv_register_blocks(blocks_for(
                &[100, 101, 200, 201, 300, 301],
                11,
                &layout,
                false,
            ))
            .unwrap();
        let ids = [
            [PagedKvBlockId::new(100), PagedKvBlockId::new(101)],
            [PagedKvBlockId::new(200), PagedKvBlockId::new(201)],
            [PagedKvBlockId::new(300), PagedKvBlockId::new(301)],
        ];
        for (sequence, blocks) in ids.iter().enumerate() {
            bind_sequence(&mut paged, sequence as u32, 1, 0, blocks, 0);
        }

        // Unequal token counts in one batch, interleaved across sequence 0
        // (3 tokens), sequence 2 (2 tokens) and sequence 1 (1 token).
        let prefill = [
            (0usize, 0u32, 1u32),
            (2, 0, 3),
            (1, 0, 2),
            (0, 1, 5),
            (2, 1, 7),
            (0, 2, 6),
        ];
        let mut builder = BatchBuilder::new(vocab);
        for &(sequence, position, token) in &prefill {
            builder
                .push_on_sequences(token, position, &[sequence as u32], true)
                .unwrap();
        }
        paged.decode(&builder.build().unwrap()).unwrap();
        for (index, &(sequence, position, _)) in prefill.iter().enumerate() {
            let got = paged.logits(index as u32).unwrap().values().to_vec();
            let diff = max_abs_diff(&got, &expected[sequence][position as usize]);
            assert!(
                diff <= 1e-5,
                "mixed prefill mismatch (unified={unified}) seq={sequence} pos={position}: diff {diff}"
            );
        }

        // Continue all three sequences in a second mixed batch with a
        // different order; state must stay isolated per sequence.
        let continuation = [
            (2usize, 2u32, next_tokens[2]),
            (0, 3, next_tokens[0]),
            (1, 1, next_tokens[1]),
        ];
        let mut builder = BatchBuilder::new(vocab);
        for &(sequence, position, token) in &continuation {
            builder
                .push_on_sequences(token, position, &[sequence as u32], true)
                .unwrap();
        }
        paged.decode(&builder.build().unwrap()).unwrap();
        for (index, &(sequence, _, _)) in continuation.iter().enumerate() {
            let got = paged.logits(index as u32).unwrap().values().to_vec();
            let diff = max_abs_diff(&got, &next_expected[sequence]);
            assert!(
                diff <= 1e-5,
                "mixed continuation mismatch (unified={unified}) seq={sequence}: diff {diff}"
            );
        }
        paged.synchronize();
        let state = paged.paged_kv_execution_state().unwrap();
        assert_eq!(state.active_sequences, 3);
        assert_eq!(state.registered_blocks, 6);
        assert_eq!(
            state.total_token_writes,
            9 * model.n_layer().unwrap() as u64
        );
        for sequence in 0..3 {
            assert_eq!(
                paged
                    .paged_kv_sequence_info(sequence)
                    .unwrap()
                    .committed_tokens,
                seq_tokens[sequence as usize].len() as u32 + 1
            );
            paged.paged_kv_remove_sequence(sequence, 1).unwrap();
        }
        for block_id in [100, 101, 200, 201, 300, 301] {
            paged
                .paged_kv_unregister_block(PagedKvBlockId::new(block_id), 11)
                .unwrap();
        }
    }
}

#[test]
fn duplicate_registration_is_atomic_and_retryable() {
    set_log_quiet(true);
    let model = Model::load(&fixture()).unwrap();
    let vocab = model.vocab_size().unwrap();
    let layout = layout_for(&model, PagedKvFormat::F32, 2);
    let mut paged = open_paged(&model, FlashAttnType::Disabled, DType::F32, 1, &layout);
    paged
        .paged_kv_register_blocks(blocks_for(&[100, 101], 7, &layout, false))
        .unwrap();

    // A mixed batch containing one already-registered ID is rejected before
    // native mutation; the existing registry and block 102 remain untouched.
    let error = paged
        .paged_kv_register_blocks(blocks_for(&[101, 102], 7, &layout, false))
        .unwrap_err();
    assert!(
        matches!(
            error,
            PagedKvError::InvalidTable(_) | PagedKvError::DuplicateBlock(_)
        ),
        "unexpected duplicate registration error: {error:?}"
    );
    assert_eq!(
        paged.paged_kv_execution_state().unwrap().registered_blocks,
        2
    );
    assert!(matches!(
        paged.paged_kv_unregister_block(PagedKvBlockId::new(102), 7),
        Err(PagedKvError::MissingBlock(_))
    ));

    // Existing blocks and sequence tables remain usable after the rejected
    // attempt.
    let ids = [PagedKvBlockId::new(100), PagedKvBlockId::new(101)];
    bind_sequence(&mut paged, 0, 1, 0, &ids, 0);
    let got = last_logits(&mut paged, vocab, 0, &[1, 5], 0);
    paged.synchronize();
    let mut baseline = Context::open(
        &model,
        &options(FlashAttnType::Disabled, DType::F32, false, 1),
    )
    .unwrap();
    let expected = last_logits(&mut baseline, vocab, 0, &[1, 5], 0);
    assert!(max_abs_diff(&got, &expected) <= 1e-5);

    // Retrying the previously rejected block ID succeeds, and a multi-block
    // sequence replacement over the expanded registry retains normal behavior.
    paged
        .paged_kv_register_blocks(blocks_for(&[102], 7, &layout, false))
        .unwrap();
    assert_eq!(
        paged.paged_kv_execution_state().unwrap().registered_blocks,
        3
    );
    let ids3 = [
        PagedKvBlockId::new(100),
        PagedKvBlockId::new(101),
        PagedKvBlockId::new(102),
    ];
    let info = paged
        .paged_kv_set_sequence(0, 2, 1, &ids3, 2)
        .expect("same-size multi-block replacement");
    assert_eq!(info.generation, 2);
    assert_eq!(info.n_blocks, 3);
    assert_eq!(info.committed_tokens, 2);
    let got_next = last_logits(&mut paged, vocab, 0, &[7], 2);
    paged.synchronize();
    let expected_next = last_logits(&mut baseline, vocab, 0, &[7], 2);
    assert!(max_abs_diff(&got_next, &expected_next) <= 1e-5);

    paged.paged_kv_remove_sequence(0, 2).unwrap();
    for id in [100, 101, 102] {
        paged
            .paged_kv_unregister_block(PagedKvBlockId::new(id), 7)
            .unwrap();
    }
    assert_eq!(
        paged.paged_kv_execution_state().unwrap().registered_blocks,
        0
    );
}

#[test]
fn shared_prefix_cow_and_immutable_blocks() {
    set_log_quiet(true);
    let model = Model::load(&fixture()).unwrap();
    let vocab = model.vocab_size().unwrap();
    let layout = layout_for(&model, PagedKvFormat::F32, 2);

    let mut baseline = Context::open(
        &model,
        &options(FlashAttnType::Disabled, DType::F32, false, 1),
    )
    .unwrap();
    let _ = last_logits(&mut baseline, vocab, 0, &[1, 5, 6], 0);
    let expected = last_logits(&mut baseline, vocab, 0, &[7], 3);

    let mut paged = open_paged(&model, FlashAttnType::Disabled, DType::F32, 3, &layout);
    paged
        .paged_kv_register_blocks(blocks_for(&[100, 101, 102], 5, &layout, false))
        .unwrap();
    let shared_ids = [PagedKvBlockId::new(100), PagedKvBlockId::new(101)];
    bind_sequence(&mut paged, 0, 1, 0, &shared_ids, 0);
    let _ = last_logits(&mut paged, vocab, 0, &[1, 5, 6], 0);
    paged.synchronize();

    // Share sequence 0's KV cells and block table onto sequence 1.
    paged.memory().unwrap().copy_seq(0, 1).unwrap();
    let copied = paged.paged_kv_sequence_info(1).unwrap();
    assert_eq!(copied.generation, 1);
    assert_eq!(copied.committed_tokens, 3);
    assert_eq!(copied.n_blocks, 2);

    // Appending to the shared partial block must fail before mutation.
    let mut builder = BatchBuilder::new(vocab);
    builder.push_on_sequences(7, 3, &[1], true).unwrap();
    let error = paged.decode(&builder.build().unwrap()).unwrap_err();
    assert!(
        error.to_string().contains("decode"),
        "unexpected error: {error}"
    );
    assert_eq!(paged.paged_kv_sequence_info(1).unwrap().committed_tokens, 3);

    // COW: copy the shared partial block bytes into private block 103, and
    // copy the full prefix block into an immutable block 200.
    let block101 = paged.paged_kv_copy_block(PagedKvBlockId::new(101)).unwrap();
    let block100 = paged.paged_kv_copy_block(PagedKvBlockId::new(100)).unwrap();
    let cow_block = PagedKvExecutionBlock {
        id: PagedKvBlockId::new(103),
        generation: 5,
        immutable: false,
        k: PagedKvHostBytes::from_bytes(block101.k.as_slice()).unwrap(),
        v: PagedKvHostBytes::from_bytes(block101.v.as_slice()).unwrap(),
    };
    let immutable_prefix = PagedKvExecutionBlock {
        id: PagedKvBlockId::new(200),
        generation: 5,
        immutable: true,
        k: PagedKvHostBytes::from_bytes(block100.k.as_slice()).unwrap(),
        v: PagedKvHostBytes::from_bytes(block100.v.as_slice()).unwrap(),
    };
    paged
        .paged_kv_register_blocks(vec![cow_block, immutable_prefix])
        .unwrap();

    // Replace sequence 1's shared table with an immutable prefix + private
    // writable tail block. Sequence 0 still owns blocks 100/101.
    let seq1_cow = [PagedKvBlockId::new(200), PagedKvBlockId::new(103)];
    bind_sequence(&mut paged, 1, 2, 1, &seq1_cow, 3);

    let got = last_logits(&mut paged, vocab, 1, &[7], 3);
    paged.synchronize();
    assert!(max_abs_diff(&expected, &got) <= 1e-5);

    // Attempting to write a fresh sequence's first token into an immutable
    // block must fail without modifying the native cell metadata.
    let mut mutable_tail =
        PagedKvExecutionBlock::zeroed(PagedKvBlockId::new(201), 5, false, &layout).unwrap();
    mutable_tail.generation = 5;
    paged.paged_kv_register_blocks(vec![mutable_tail]).unwrap();
    let seq2_ids = [PagedKvBlockId::new(200), PagedKvBlockId::new(201)];
    bind_sequence(&mut paged, 2, 1, 0, &seq2_ids, 0);
    let mut builder = BatchBuilder::new(vocab);
    builder.push_on_sequences(7, 0, &[2], true).unwrap();
    let error = paged.decode(&builder.build().unwrap()).unwrap_err();
    assert!(
        error.to_string().contains("decode"),
        "unexpected error: {error}"
    );
    assert_eq!(paged.paged_kv_sequence_info(2).unwrap().committed_tokens, 0);
    paged.synchronize();

    // Removing sequence 2 leaves immutable prefix readable/unreferenced for it;
    // unregistering while still referenced by sequence 1 must be rejected.
    paged.paged_kv_remove_sequence(2, 1).unwrap();
    assert!(paged
        .paged_kv_unregister_block(PagedKvBlockId::new(200), 5)
        .is_err());
    assert!(paged
        .paged_kv_unregister_block(PagedKvBlockId::new(100), 5)
        .is_err());
}

#[test]
fn truncation_and_table_generation_validation() {
    set_log_quiet(true);
    let model = Model::load(&fixture()).unwrap();
    let vocab = model.vocab_size().unwrap();
    let layout = layout_for(&model, PagedKvFormat::F32, 2);

    let mut baseline = Context::open(
        &model,
        &options(FlashAttnType::Disabled, DType::F32, false, 1),
    )
    .unwrap();
    let expected = last_logits(&mut baseline, vocab, 0, &[1, 5, 8], 0);

    let mut paged = open_paged(&model, FlashAttnType::Disabled, DType::F32, 1, &layout);
    paged
        .paged_kv_register_blocks(blocks_for(&[100, 101], 4, &layout, false))
        .unwrap();
    let ids = [PagedKvBlockId::new(100), PagedKvBlockId::new(101)];
    bind_sequence(&mut paged, 0, 1, 0, &ids, 0);
    let _ = last_logits(&mut paged, vocab, 0, &[1, 5, 6], 0);
    paged.synchronize();

    // Truncate positions 2.. and rebind the same capacity blocks with updated
    // generation / committed token count.
    paged.memory().unwrap().remove_range(0, 2, None).unwrap();
    assert_eq!(paged.memory().unwrap().pos_max(0).unwrap(), Some(1));
    bind_sequence(&mut paged, 0, 2, 1, &ids, 2);
    let info = paged.paged_kv_sequence_info(0).unwrap();
    assert_eq!(info.generation, 2);
    assert_eq!(info.committed_tokens, 2);
    assert_eq!(info.capacity_tokens, 4);

    // Stale generation is rejected and leaves the current table intact.
    let stale = paged.paged_kv_set_sequence(0, 3, 1, &ids, 2).unwrap_err();
    assert!(
        matches!(
            stale,
            PagedKvError::NativeStatus { .. } | PagedKvError::StaleGeneration { .. }
        ),
        "unexpected stale error: {stale:?}"
    );
    assert_eq!(paged.paged_kv_sequence_info(0).unwrap().generation, 2);

    let got = last_logits(&mut paged, vocab, 0, &[8], 2);
    paged.synchronize();
    assert!(max_abs_diff(&expected, &got) <= 1e-5);
    assert_eq!(paged.paged_kv_sequence_info(0).unwrap().committed_tokens, 3);
}

#[test]
fn failure_recovery_and_block_lifecycle() {
    set_log_quiet(true);
    let model = Model::load(&fixture()).unwrap();
    let vocab = model.vocab_size().unwrap();
    let layout = layout_for(&model, PagedKvFormat::F32, 2);

    let mut baseline = Context::open(
        &model,
        &options(FlashAttnType::Disabled, DType::F32, false, 1),
    )
    .unwrap();
    let expected = last_logits(&mut baseline, vocab, 0, &[1, 5, 6], 0);

    let mut paged = open_paged(&model, FlashAttnType::Disabled, DType::F32, 1, &layout);
    let ids = [PagedKvBlockId::new(100)];
    paged
        .paged_kv_register_blocks(blocks_for(&[100, 101], 8, &layout, false))
        .unwrap();

    // Missing sequence table fails cleanly and does not consume a cell.
    let mut builder = BatchBuilder::new(vocab);
    for (index, &token) in [1u32, 5, 6].iter().enumerate() {
        builder.push(token, index as u32, index == 2).unwrap();
    }
    let batch = builder.build().unwrap();
    assert!(paged.decode(&batch).is_err());
    paged.synchronize();

    // Bind only one block (capacity 2) then decode 3 tokens: capacity failure
    // leaves the committed sequence empty and recoverable.
    bind_sequence(&mut paged, 0, 1, 0, &ids, 0);
    assert!(paged.decode(&batch).is_err());
    paged.synchronize();
    assert_eq!(paged.paged_kv_sequence_info(0).unwrap().committed_tokens, 0);
    assert_eq!(paged.memory().unwrap().pos_max(0).unwrap(), None);

    // Expand table with the second block and recover without recreating context.
    let ids2 = [PagedKvBlockId::new(100), PagedKvBlockId::new(101)];
    bind_sequence(&mut paged, 0, 2, 1, &ids2, 0);
    paged.decode(&batch).unwrap();
    let got = paged.logits(2).unwrap().values().to_vec();
    paged.synchronize();
    assert!(max_abs_diff(&expected, &got) <= 1e-5);

    // Stale block generation rejection.
    let error = paged
        .paged_kv_unregister_block(PagedKvBlockId::new(101), 7)
        .unwrap_err();
    assert!(matches!(
        error,
        PagedKvError::StaleGeneration {
            expected: 7,
            actual: 8
        }
    ));

    // Release requires sequence removal first; unregister is rejected while
    // referenced, then succeeds once unreferenced, and double-release fails.
    assert!(paged
        .paged_kv_unregister_block(PagedKvBlockId::new(100), 8)
        .is_err());
    paged.synchronize();
    paged.paged_kv_remove_sequence(0, 2).unwrap();
    paged
        .paged_kv_unregister_block(PagedKvBlockId::new(100), 8)
        .unwrap();
    paged
        .paged_kv_unregister_block(PagedKvBlockId::new(101), 8)
        .unwrap();
    let error = paged
        .paged_kv_unregister_block(PagedKvBlockId::new(100), 8)
        .unwrap_err();
    assert!(matches!(error, PagedKvError::MissingBlock(_)));
    // Using an unregistered block in a table fails validation.
    let error = paged.paged_kv_set_sequence(0, 3, 0, &ids2, 0).unwrap_err();
    assert!(matches!(error, PagedKvError::MissingBlock(_)));
}

#[test]
fn unsupported_configurations_are_rejected_explicitly() {
    set_log_quiet(true);
    let model = Model::load(&fixture()).unwrap();
    let layout = layout_for(&model, PagedKvFormat::F32, 2);

    // Contiguous context does not expose paged execution controls.
    let mut contiguous = Context::open(
        &model,
        &options(FlashAttnType::Disabled, DType::F32, false, 1),
    )
    .unwrap();
    assert!(!contiguous.paged_kv_enabled());
    assert!(matches!(
        contiguous.paged_kv_configure(&layout),
        Err(PagedKvError::Unsupported(_))
    ));

    // Paged mode rejects an unsupported architecture explicitly.
    let dsv4_path = support::fixture_path("FORGE_TEST_DSV4_MODEL", support::TINY_DSV4);
    let dsv4_model = Model::load(&dsv4_path).unwrap();
    let mut dsv4_options = options(FlashAttnType::Disabled, DType::F32, true, 1);
    dsv4_options.n_ctx = 32;
    assert!(Context::open(&dsv4_model, &dsv4_options).is_err());

    // Paged mode rejects non-F32/F16/BF16 KV types.
    let mut quant_options = options(FlashAttnType::Disabled, DType::F32, true, 1);
    quant_options.type_k = DType::Q8_0;
    quant_options.type_v = DType::Q8_0;
    assert!(Context::open(&model, &quant_options).is_err());
}
#[test]
fn block_table_controls_native_attention_reads() {
    set_log_quiet(true);
    let model = Model::load(&fixture()).unwrap();
    let vocab = model.vocab_size().unwrap();
    let layout = layout_for(&model, PagedKvFormat::F32, 2);

    let mut baseline = Context::open(
        &model,
        &options(FlashAttnType::Disabled, DType::F32, false, 1),
    )
    .unwrap();
    let _ = last_logits(&mut baseline, vocab, 0, &[1, 5, 6], 0);
    let expected_next = last_logits(&mut baseline, vocab, 0, &[7], 3);

    let mut paged = open_paged(&model, FlashAttnType::Disabled, DType::F32, 1, &layout);
    paged
        .paged_kv_register_blocks(blocks_for(&[100, 101], 2, &layout, false))
        .unwrap();
    let ids = [PagedKvBlockId::new(100), PagedKvBlockId::new(101)];
    bind_sequence(&mut paged, 0, 1, 0, &ids, 0);
    let _ = last_logits(&mut paged, vocab, 0, &[1, 5, 6], 0);
    paged.synchronize();

    // Reorder the logical-to-physical table. If native attention ignored the
    // table and read a hidden cache, the output would stay equal to the
    // contiguous baseline.
    let swapped = [PagedKvBlockId::new(101), PagedKvBlockId::new(100)];
    bind_sequence(&mut paged, 0, 2, 1, &swapped, 3);
    let wrong = last_logits(&mut paged, vocab, 0, &[7], 3);
    paged.synchronize();
    let diff = max_abs_diff(&expected_next, &wrong);
    assert!(
        diff > 1e-4,
        "reordered block table did not change native attention output (diff {diff})"
    );
}

#[test]
fn block_release_rejected_while_execution_inflight() {
    set_log_quiet(true);
    let model = Model::load(&fixture()).unwrap();
    let vocab = model.vocab_size().unwrap();
    let layout = layout_for(&model, PagedKvFormat::F16, 2);
    let mut context = open_paged(&model, FlashAttnType::Disabled, DType::F16, 1, &layout);
    context
        .paged_kv_register_blocks(blocks_for(&[100, 101], 3, &layout, false))
        .unwrap();
    let ids = [PagedKvBlockId::new(100), PagedKvBlockId::new(101)];
    bind_sequence(&mut context, 0, 1, 0, &ids, 0);

    let mut builder = BatchBuilder::new(vocab);
    builder.push(1, 0, true).unwrap();
    context.decode(&builder.build().unwrap()).unwrap();
    let lifetime = context.lifetime_state().unwrap();
    if lifetime.inflight {
        assert!(matches!(
            context.paged_kv_unregister_block(PagedKvBlockId::new(101), 3),
            Err(PagedKvError::Inflight)
        ));
        assert!(matches!(
            context.paged_kv_set_sequence(0, 2, 1, &ids, 0),
            Err(PagedKvError::Inflight)
        ));
    }
    context.synchronize();
    assert_eq!(
        context.paged_kv_sequence_info(0).unwrap().committed_tokens,
        1
    );
    context.paged_kv_remove_sequence(0, 1).unwrap();
    context
        .paged_kv_unregister_block(PagedKvBlockId::new(100), 3)
        .unwrap();
    context
        .paged_kv_unregister_block(PagedKvBlockId::new(101), 3)
        .unwrap();
}
