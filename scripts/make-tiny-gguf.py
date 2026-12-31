#!/usr/bin/env python3
"""Generate minimal loadable LLAMA GGUFs for ForgeCore testing.

Deterministic (seeds 7/8/9/10/11). Default mode writes the decode-path fixture:
tiny dims vocab=32, embd=8, heads=2, kv=2, layers=1, ff=16, ctx=64 —
about 7 KB. `--tok` mode writes the SPM tokenizer fixture instead: same
dims except vocab=269 (`<unk> <s> </s>`, ten `tokN` pieces, full
`<0xXX>` byte coverage so SPM byte fallback never throws) with
add_bos/add_eos both true. `--bpe` mode writes a GPT-2-style BPE
fixture (vocab 11: `<unk> <s> </s>`, `h e l o`, `he lo hel hello`)
with no add_bos/add_eos. `--dsv4` writes the DeepSeek-V4 KV fixture.
`--qwen2moe` writes a standard-attention Qwen2MoE fixture with routed and
shared experts, dense layer matrices and paged-KV geometry for the R11.9
three-resource CPU combination matrix. `--gptneox` writes a minimal
standard-attention GPT-NeoX fixture (fused QKV, partial RoPE, parallel
residual) for paged-KV capability-gate and parity coverage.
The committed test fixtures under `crates/forge-core/tests/fixtures/gguf/`
are generated with this script (padded to a 4096-byte boundary); an explicit
output path can also be used for ad-hoc fixtures (e.g. under
`$FORGE_LLAMA_DIR/models`). See docs/NATIVE.md and docs/VERIFICATION.md.

Requires: pip install gguf numpy (with PIP_TARGET outside the repo).

Usage:
    PYTHONPATH="$FORGE_LLAMA_DIR/py" python3 scripts/make-tiny-gguf.py \
        "$FORGE_LLAMA_DIR/models/tiny-llama.gguf"
    PYTHONPATH="$FORGE_LLAMA_DIR/py" python3 scripts/make-tiny-gguf.py --tok \
        "$FORGE_LLAMA_DIR/models/tiny-tok.gguf"
    PYTHONPATH="$FORGE_LLAMA_DIR/py" python3 scripts/make-tiny-gguf.py --bpe \
        "$FORGE_LLAMA_DIR/models/tiny-bpe.gguf"
    PYTHONPATH="$FORGE_LLAMA_DIR/py" python3 scripts/make-tiny-gguf.py --qwen2moe \
        "$FORGE_LLAMA_DIR/models/tiny-qwen2moe.gguf"
    PYTHONPATH="$FORGE_LLAMA_DIR/py" python3 scripts/make-tiny-gguf.py --gptneox \
        "$FORGE_LLAMA_DIR/models/tiny-gptneox.gguf"
"""
import sys

import numpy as np

import gguf

VOCAB, EMBD, N_HEAD, N_KV, N_LAYER, N_FF, N_CTX = 32, 8, 2, 2, 1, 16, 64

rng = np.random.default_rng(7)


def rand(*shape):
    return (rng.standard_normal(shape) * 0.1).astype(np.float32)


def main(path):
    writer = gguf.GGUFWriter(path, arch="llama", use_temp_file=False)
    writer.add_vocab_size(VOCAB)
    writer.add_context_length(N_CTX)
    writer.add_embedding_length(EMBD)
    writer.add_block_count(N_LAYER)
    writer.add_feed_forward_length(N_FF)
    writer.add_head_count(N_HEAD)
    writer.add_head_count_kv(N_KV)
    writer.add_rope_freq_base(10000.0)
    writer.add_layer_norm_rms_eps(1e-5)

    writer.add_tokenizer_model("llama")
    tokens = [f"tok{i}" for i in range(VOCAB)]
    tokens[0], tokens[1], tokens[2] = "<unk>", "<s>", "</s>"
    writer.add_token_list(tokens)
    writer.add_token_scores([0.0] * VOCAB)
    writer.add_token_types([2, 3, 3] + [1] * (VOCAB - 3))
    writer.add_token_merges(["t o", "k e", "t o k"])
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_unk_token_id(0)

    # numpy shape (d1, d0) -> gguf ne [d0, d1]
    writer.add_tensor("token_embd.weight", rand(VOCAB, EMBD))
    for i in range(N_LAYER):
        prefix = f"blk.{i}."
        writer.add_tensor(prefix + "attn_norm.weight", rand(EMBD))
        writer.add_tensor(prefix + "attn_q.weight", rand(EMBD, EMBD))
        writer.add_tensor(prefix + "attn_k.weight", rand(EMBD, EMBD))
        writer.add_tensor(prefix + "attn_v.weight", rand(EMBD, EMBD))
        writer.add_tensor(prefix + "attn_output.weight", rand(EMBD, EMBD))
        writer.add_tensor(prefix + "ffn_norm.weight", rand(EMBD))
        writer.add_tensor(prefix + "ffn_gate.weight", rand(N_FF, EMBD))
        writer.add_tensor(prefix + "ffn_up.weight", rand(N_FF, EMBD))
        writer.add_tensor(prefix + "ffn_down.weight", rand(EMBD, N_FF))
    writer.add_tensor("output_norm.weight", rand(EMBD))
    writer.add_tensor("output.weight", rand(VOCAB, EMBD))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {path}")


# Tokenizer fixture: <unk> <s> </s> (ids 0-2), tok0..tok9 (ids 3-12),
# <0x00>..<0xFF> byte pieces (ids 13-268). SPM byte fallback looks up
# "<0xXX>" (uppercase hex) then the raw byte; without byte pieces any
# non-empty encode throws std::out_of_range across the FFI boundary.
TOK_VOCAB = 3 + 10 + 256
TOK_WORDS = 10


def main_tok(path):
    local_rng = np.random.default_rng(8)

    def trand(*shape):
        return (local_rng.standard_normal(shape) * 0.1).astype(np.float32)

    writer = gguf.GGUFWriter(path, arch="llama", use_temp_file=False)
    writer.add_vocab_size(TOK_VOCAB)
    writer.add_context_length(N_CTX)
    writer.add_embedding_length(EMBD)
    writer.add_block_count(N_LAYER)
    writer.add_feed_forward_length(N_FF)
    writer.add_head_count(N_HEAD)
    writer.add_head_count_kv(N_KV)
    writer.add_rope_freq_base(10000.0)
    writer.add_layer_norm_rms_eps(1e-5)

    writer.add_tokenizer_model("llama")
    tokens = ["<unk>", "<s>", "</s>"]
    tokens += [f"tok{i}" for i in range(TOK_WORDS)]
    tokens += [f"<0x{b:02X}>" for b in range(256)]
    writer.add_token_list(tokens)
    writer.add_token_scores([0.0] * TOK_VOCAB)
    writer.add_token_types([2, 3, 3] + [1] * TOK_WORDS + [6] * 256)
    writer.add_token_merges(["t o", "k e", "t o k"])
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_unk_token_id(0)
    writer.add_add_bos_token(True)
    writer.add_add_eos_token(True)

    # numpy shape (d1, d0) -> gguf ne [d0, d1]
    writer.add_tensor("token_embd.weight", trand(TOK_VOCAB, EMBD))
    for i in range(N_LAYER):
        prefix = f"blk.{i}."
        writer.add_tensor(prefix + "attn_norm.weight", trand(EMBD))
        writer.add_tensor(prefix + "attn_q.weight", trand(EMBD, EMBD))
        writer.add_tensor(prefix + "attn_k.weight", trand(EMBD, EMBD))
        writer.add_tensor(prefix + "attn_v.weight", trand(EMBD, EMBD))
        writer.add_tensor(prefix + "attn_output.weight", trand(EMBD, EMBD))
        writer.add_tensor(prefix + "ffn_norm.weight", trand(EMBD))
        writer.add_tensor(prefix + "ffn_gate.weight", trand(N_FF, EMBD))
        writer.add_tensor(prefix + "ffn_up.weight", trand(N_FF, EMBD))
        writer.add_tensor(prefix + "ffn_down.weight", trand(EMBD, N_FF))
    writer.add_tensor("output_norm.weight", trand(EMBD))
    writer.add_tensor("output.weight", trand(TOK_VOCAB, EMBD))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {path}")


# BPE fixture: GPT-2-style vocabulary and merge ranks. The merge order
# is significant: "hello" must merge h+e, then he+l, then l+o, then
# hel+lo, producing the single id 10 token. add_bos/add_eos are false,
# matching the GPT-2 convention and exercising the non-SPM metadata path.
BPE_VOCAB = 11
BPE_TOKENS = [
    "<unk>", "<s>", "</s>", "h", "e", "l", "o",
    "he", "lo", "hel", "hello",
]
BPE_MERGES = ["h e", "he l", "l o", "hel lo"]


def main_bpe(path):
    local_rng = np.random.default_rng(10)

    def brand(*shape):
        return (local_rng.standard_normal(shape) * 0.1).astype(np.float32)

    writer = gguf.GGUFWriter(path, arch="llama", use_temp_file=False)
    writer.add_vocab_size(BPE_VOCAB)
    writer.add_context_length(N_CTX)
    writer.add_embedding_length(EMBD)
    writer.add_block_count(N_LAYER)
    writer.add_feed_forward_length(N_FF)
    writer.add_head_count(N_HEAD)
    writer.add_head_count_kv(N_KV)
    writer.add_rope_freq_base(10000.0)
    writer.add_layer_norm_rms_eps(1e-5)

    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("default")
    writer.add_token_list(BPE_TOKENS)
    writer.add_token_scores([0.0] * BPE_VOCAB)
    writer.add_token_types([2, 3, 3] + [1] * (BPE_VOCAB - 3))
    writer.add_token_merges(BPE_MERGES)
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_unk_token_id(0)
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)

    # numpy shape (d1, d0) -> gguf ne [d0, d1]
    writer.add_tensor("token_embd.weight", brand(BPE_VOCAB, EMBD))
    for i in range(N_LAYER):
        prefix = f"blk.{i}."
        writer.add_tensor(prefix + "attn_norm.weight", brand(EMBD))
        writer.add_tensor(prefix + "attn_q.weight", brand(EMBD, EMBD))
        writer.add_tensor(prefix + "attn_k.weight", brand(EMBD, EMBD))
        writer.add_tensor(prefix + "attn_v.weight", brand(EMBD, EMBD))
        writer.add_tensor(prefix + "attn_output.weight", brand(EMBD, EMBD))
        writer.add_tensor(prefix + "ffn_norm.weight", brand(EMBD))
        writer.add_tensor(prefix + "ffn_gate.weight", brand(N_FF, EMBD))
        writer.add_tensor(prefix + "ffn_up.weight", brand(N_FF, EMBD))
        writer.add_tensor(prefix + "ffn_down.weight", brand(EMBD, N_FF))
    writer.add_tensor("output_norm.weight", brand(EMBD))
    writer.add_tensor("output.weight", brand(BPE_VOCAB, EMBD))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {path}")


# Qwen2MoE fixture: minimal standard-attention MoE model that exercises all
# three R11.9 external streaming resources in one context: a dense external
# layer matrix (native MUL_MAT), dynamically bound routed expert slices
# (native MUL_MAT_ID) and external paged KV blocks (native paged attention).
# Deterministic (seed 11). The shared expert branch is required by the loader
# and graph; only routed experts are externally bindable.
Q2MOE_VOCAB, Q2MOE_EMBD, Q2MOE_HEAD, Q2MOE_KV_HEAD = 32, 16, 2, 2
Q2MOE_LAYER, Q2MOE_FF, Q2MOE_EXPERT, Q2MOE_EXPERT_USED = 2, 16, 4, 2
Q2MOE_FF_EXP, Q2MOE_FF_SHEXP = 8, 4
Q2MOE_HEAD_DIM = Q2MOE_EMBD // Q2MOE_HEAD
Q2MOE_KV_DIM = Q2MOE_KV_HEAD * Q2MOE_HEAD_DIM


def main_qwen2moe(path):
    local_rng = np.random.default_rng(11)

    def qrand(*shape):
        return (local_rng.standard_normal(shape) * 0.1).astype(np.float32)

    arch = "qwen2moe"
    writer = gguf.GGUFWriter(path, arch=arch, use_temp_file=False)
    writer.add_vocab_size(Q2MOE_VOCAB)
    writer.add_context_length(N_CTX)
    writer.add_embedding_length(Q2MOE_EMBD)
    writer.add_block_count(Q2MOE_LAYER)
    writer.add_feed_forward_length(Q2MOE_FF)
    writer.add_head_count(Q2MOE_HEAD)
    writer.add_head_count_kv(Q2MOE_KV_HEAD)
    writer.add_rope_freq_base(10000.0)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_uint32(f"{arch}.expert_feed_forward_length", Q2MOE_FF_EXP)
    writer.add_uint32(f"{arch}.expert_shared_feed_forward_length", Q2MOE_FF_SHEXP)
    writer.add_uint32(f"{arch}.expert_count", Q2MOE_EXPERT)
    writer.add_uint32(f"{arch}.expert_used_count", Q2MOE_EXPERT_USED)
    writer.add_uint32(f"{arch}.expert_shared_count", 1)
    writer.add_float32(f"{arch}.expert_weights_scale", 1.0)
    writer.add_bool(f"{arch}.expert_weights_norm", False)

    writer.add_tokenizer_model("llama")
    tokens = [f"tok{i}" for i in range(Q2MOE_VOCAB)]
    tokens[0], tokens[1], tokens[2] = "<unk>", "<s>", "</s>"
    writer.add_token_list(tokens)
    writer.add_token_scores([0.0] * Q2MOE_VOCAB)
    writer.add_token_types([2, 3, 3] + [1] * (Q2MOE_VOCAB - 3))
    writer.add_token_merges(["t o", "k e", "t o k"])
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_unk_token_id(0)

    E, V = Q2MOE_EMBD, Q2MOE_VOCAB
    writer.add_tensor("token_embd.weight", qrand(V, E))
    writer.add_tensor("output_norm.weight", qrand(E))
    writer.add_tensor("output.weight", qrand(V, E))
    for i in range(Q2MOE_LAYER):
        p = f"blk.{i}."
        writer.add_tensor(p + "attn_norm.weight", qrand(E))
        writer.add_tensor(p + "attn_q.weight", qrand(E, E))
        writer.add_tensor(p + "attn_k.weight", qrand(Q2MOE_KV_DIM, E))
        writer.add_tensor(p + "attn_v.weight", qrand(Q2MOE_KV_DIM, E))
        writer.add_tensor(p + "attn_q.bias", qrand(E))
        writer.add_tensor(p + "attn_k.bias", qrand(Q2MOE_KV_DIM))
        writer.add_tensor(p + "attn_v.bias", qrand(Q2MOE_KV_DIM))
        writer.add_tensor(p + "attn_output.weight", qrand(E, E))
        writer.add_tensor(p + "ffn_norm.weight", qrand(E))
        writer.add_tensor(p + "ffn_gate_inp.weight", qrand(Q2MOE_EXPERT, E))
        writer.add_tensor(
            p + "ffn_gate_exps.weight", qrand(Q2MOE_EXPERT, Q2MOE_FF_EXP, E)
        )
        writer.add_tensor(
            p + "ffn_up_exps.weight", qrand(Q2MOE_EXPERT, Q2MOE_FF_EXP, E)
        )
        writer.add_tensor(
            p + "ffn_down_exps.weight", qrand(Q2MOE_EXPERT, E, Q2MOE_FF_EXP)
        )
        writer.add_tensor(p + "ffn_gate_inp_shexp.weight", qrand(E))
        writer.add_tensor(p + "ffn_gate_shexp.weight", qrand(Q2MOE_FF_SHEXP, E))
        writer.add_tensor(p + "ffn_up_shexp.weight", qrand(Q2MOE_FF_SHEXP, E))
        writer.add_tensor(p + "ffn_down_shexp.weight", qrand(E, Q2MOE_FF_SHEXP))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {path}")


# GPT-NeoX fixture: standard homogeneous attention with fused QKV, partial
# RoPE (4 of 8 head dimensions) and parallel residual. Deterministic (seed 12).
GNX_VOCAB, GNX_EMBD, GNX_HEAD, GNX_LAYER, GNX_FF, GNX_ROT = 11, 32, 4, 2, 64, 4


def main_gptneox(path):
    local_rng = np.random.default_rng(12)

    def grand(*shape):
        return (local_rng.standard_normal(shape) * 0.1).astype(np.float32)

    E, V, H, F = GNX_EMBD, GNX_VOCAB, GNX_HEAD, GNX_FF
    writer = gguf.GGUFWriter(path, arch="gptneox", use_temp_file=False)
    writer.add_vocab_size(V)
    writer.add_context_length(N_CTX)
    writer.add_embedding_length(E)
    writer.add_block_count(GNX_LAYER)
    writer.add_feed_forward_length(F)
    writer.add_head_count(H)
    writer.add_rope_freq_base(10000.0)
    writer.add_float32("gptneox.attention.layer_norm_epsilon", 1e-5)
    writer.add_bool("gptneox.use_parallel_residual", True)
    writer.add_uint32("gptneox.rope.dimension_count", GNX_ROT)

    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("default")
    writer.add_token_list(BPE_TOKENS)
    writer.add_token_scores([0.0] * BPE_VOCAB)
    writer.add_token_types([2, 3, 3] + [1] * (BPE_VOCAB - 3))
    writer.add_token_merges(BPE_MERGES)
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_unk_token_id(0)
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)

    writer.add_tensor("token_embd.weight", grand(V, E))
    writer.add_tensor("output_norm.weight", grand(E))
    writer.add_tensor("output_norm.bias", grand(E))
    writer.add_tensor("output.weight", grand(V, E))
    for i in range(GNX_LAYER):
        p = f"blk.{i}."
        writer.add_tensor(p + "attn_norm.weight", grand(E))
        writer.add_tensor(p + "attn_norm.bias", grand(E))
        writer.add_tensor(p + "attn_qkv.weight", grand(3 * E, E))
        writer.add_tensor(p + "attn_qkv.bias", grand(3 * E))
        writer.add_tensor(p + "attn_output.weight", grand(E, E))
        writer.add_tensor(p + "attn_output.bias", grand(E))
        writer.add_tensor(p + "ffn_norm.weight", grand(E))
        writer.add_tensor(p + "ffn_norm.bias", grand(E))
        writer.add_tensor(p + "ffn_up.weight", grand(F, E))
        writer.add_tensor(p + "ffn_up.bias", grand(F))
        writer.add_tensor(p + "ffn_down.weight", grand(E, F))
        writer.add_tensor(p + "ffn_down.bias", grand(E))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {path}")


# DSV4 fixture: minimal loadable DeepSeek-V4 GGUF exercising the
# llama_kv_cache_dsv4 memory class (arch-gated seq < n_seq_max
# invariant). Two layers (ratios 4 and 128: every compressor cache
# owns a layer — a layer-less cache with forced indexer rotation
# divides by zero natively), 2 experts / 1 shared,
# hyper-connection mult 4 (native asserts hc == 4). Deterministic
# (seed 9).
DSV4_VOCAB, DSV4_EMBD, DSV4_HEAD, DSV4_QLORA = 32, 16, 2, 4
DSV4_N_EXP, DSV4_N_FF_EXP, DSV4_N_SHEXP = 2, 8, 1
DSV4_O_GROUPS, DSV4_O_LORA, DSV4_HC = 2, 4, 4  # hc_mult 4: native asserts hc == 4
DSV4_HEAD_K = DSV4_EMBD // DSV4_HEAD  # 8 (loader fallback n_embd/n_head)


def main_dsv4(path):
    local_rng = np.random.default_rng(9)

    def drand(*shape):
        return (local_rng.standard_normal(shape) * 0.1).astype(np.float32)

    arch = "deepseek4"
    writer = gguf.GGUFWriter(path, arch=arch, use_temp_file=False)
    writer.add_vocab_size(DSV4_VOCAB)
    writer.add_context_length(N_CTX)
    writer.add_embedding_length(DSV4_EMBD)
    writer.add_block_count(2)
    writer.add_feed_forward_length(N_FF)
    writer.add_head_count(DSV4_HEAD)
    writer.add_head_count_kv(1)
    writer.add_rope_freq_base(10000.0)
    writer.add_layer_norm_rms_eps(1e-5)
    # DeepSeek-V4 arch keys (all required by the loader).
    writer.add_uint32(f"{arch}.attention.q_lora_rank", DSV4_QLORA)
    writer.add_uint32(f"{arch}.attention.sliding_window", 8)
    writer.add_uint32(f"{arch}.expert_count", DSV4_N_EXP)
    writer.add_uint32(f"{arch}.expert_used_count", 1)
    writer.add_uint32(f"{arch}.expert_feed_forward_length", DSV4_N_FF_EXP)
    writer.add_uint32(f"{arch}.expert_shared_count", DSV4_N_SHEXP)
    writer.add_float32(f"{arch}.expert_weights_scale", 1.0)
    writer.add_bool(f"{arch}.expert_weights_norm", True)
    writer.add_float32(f"{arch}.swiglu_clamp_exp", 7.0)
    writer.add_uint32(f"{arch}.attention.indexer.head_count", 1)
    # 64: differs from head_k (8) so only the indexer cache takes
    # the forced Hadamard path, and 64 rows always divide its nrot 64.
    writer.add_uint32(f"{arch}.attention.indexer.key_length", 64)
    writer.add_uint32(f"{arch}.attention.indexer.top_k", 1)
    writer.add_uint32(f"{arch}.attention.output_group_count", DSV4_O_GROUPS)
    writer.add_uint32(f"{arch}.attention.output_lora_rank", DSV4_O_LORA)
    writer.add_float32(f"{arch}.attention.compress_rope_freq_base", 10000.0)
    writer.add_uint32(f"{arch}.hyper_connection.count", DSV4_HC)
    writer.add_uint32(f"{arch}.hyper_connection.sinkhorn_iterations", 1)
    writer.add_float32(f"{arch}.hyper_connection.epsilon", 1e-5)
    writer.add_uint32(f"{arch}.hash_layer_count", 0)
    writer.add_key_value(
        f"{arch}.attention.compress_ratios", [4, 128],
        gguf.GGUFValueType.ARRAY,
        gguf.GGUFValueType.UINT32)
    writer.add_uint32(f"{arch}.expert_gating_func", 4)  # sqrtsoftplus

    writer.add_tokenizer_model("llama")
    tokens = [f"tok{i}" for i in range(DSV4_VOCAB)]
    tokens[0], tokens[1], tokens[2] = "<unk>", "<s>", "</s>"
    writer.add_token_list(tokens)
    writer.add_token_scores([0.0] * DSV4_VOCAB)
    writer.add_token_types([2, 3, 3] + [1] * (DSV4_VOCAB - 3))
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_unk_token_id(0)

    # numpy shape is the reverse of the gguf ne[] order.
    E, H, Q, K = DSV4_EMBD, DSV4_HEAD, DSV4_QLORA, DSV4_HEAD_K
    writer.add_tensor("token_embd.weight", drand(DSV4_VOCAB, E))
    writer.add_tensor("output_norm.weight", drand(E))
    writer.add_tensor("output.weight", drand(DSV4_VOCAB, E))
    writer.add_tensor("output_hc_fn.weight", drand(DSV4_HC, DSV4_HC * E))
    writer.add_tensor("output_hc_base.weight", drand(DSV4_HC))
    writer.add_tensor("output_hc_scale.weight", drand(1))
    mix = (2 + DSV4_HC) * DSV4_HC
    shexp = DSV4_N_FF_EXP * DSV4_N_SHEXP
    for i, ratio in enumerate([4, 128]):
        p = f"blk.{i}."
        writer.add_tensor(p + "attn_norm.weight", drand(E))
        writer.add_tensor(p + "attn_sinks.weight", drand(H))
        writer.add_tensor(p + "attn_q_a.weight", drand(Q, E))
        writer.add_tensor(p + "attn_q_a_norm.weight", drand(Q))
        writer.add_tensor(p + "attn_q_b.weight", drand(H * K, Q))
        writer.add_tensor(p + "attn_kv.weight", drand(K, E))
        writer.add_tensor(p + "attn_kv_a_norm.weight", drand(K))
        writer.add_tensor(p + "attn_output_a.weight",
                          drand(DSV4_O_GROUPS, DSV4_O_LORA,
                                H * K // DSV4_O_GROUPS))
        writer.add_tensor(p + "attn_output_b.weight",
                          drand(E, DSV4_O_GROUPS * DSV4_O_LORA))
        writer.add_tensor(p + "hc_attn_fn.weight", drand(mix, DSV4_HC * E))
        writer.add_tensor(p + "hc_attn_base.weight", drand(mix))
        writer.add_tensor(p + "hc_attn_scale.weight", drand(3))
        writer.add_tensor(p + "hc_ffn_fn.weight", drand(mix, DSV4_HC * E))
        writer.add_tensor(p + "hc_ffn_base.weight", drand(mix))
        writer.add_tensor(p + "hc_ffn_scale.weight", drand(3))
        # Compressor (coff 2 for ratio 4, else 1); ratio 4 also
        # carries the lightning-indexer tensors.
        coff = 2 if ratio == 4 else 1
        writer.add_tensor(p + "attn_compressor_kv.weight",
                          drand(coff * K, E))
        writer.add_tensor(p + "attn_compressor_gate.weight",
                          drand(coff * K, E))
        writer.add_tensor(p + "attn_compressor_ape.weight",
                          drand(ratio, coff * K))
        writer.add_tensor(p + "attn_compressor_norm.weight", drand(K))
        if ratio == 4:
            writer.add_tensor(p + "indexer.proj.weight", drand(1, E))
            writer.add_tensor(p + "indexer.attn_q_b.weight", drand(64, Q))
            writer.add_tensor(p + "indexer_compressor_kv.weight",
                              drand(128, E))
            writer.add_tensor(p + "indexer_compressor_gate.weight",
                              drand(128, E))
            writer.add_tensor(p + "indexer_compressor_ape.weight",
                              drand(4, 128))
            writer.add_tensor(p + "indexer_compressor_norm.weight",
                              drand(64))
        # MoE (hash_layer_count 0 -> exp_probs_b path).
        writer.add_tensor(p + "ffn_gate_inp.weight", drand(DSV4_N_EXP, E))
        writer.add_tensor(p + "exp_probs_b.bias", drand(DSV4_N_EXP))
        writer.add_tensor(p + "ffn_norm.weight", drand(E))
        writer.add_tensor(p + "ffn_gate_exps.weight",
                          drand(DSV4_N_EXP, DSV4_N_FF_EXP, E))
        writer.add_tensor(p + "ffn_down_exps.weight",
                          drand(DSV4_N_EXP, E, DSV4_N_FF_EXP))
        writer.add_tensor(p + "ffn_up_exps.weight",
                          drand(DSV4_N_EXP, DSV4_N_FF_EXP, E))
        writer.add_tensor(p + "ffn_gate_shexp.weight", drand(shexp, E))
        writer.add_tensor(p + "ffn_down_shexp.weight", drand(E, shexp))
        writer.add_tensor(p + "ffn_up_shexp.weight", drand(shexp, E))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {path}")


PAGE_SIZE = 4096


def pad_to_page(path):
    """Pad the GGUF file to a page boundary for deterministic mapping tests.

    Native tensor page sampling requires a page-aligned mapping range; padding
    trailing bytes keeps the parsed descriptors/weights unchanged.
    """
    from pathlib import Path

    target = Path(path)
    data = target.read_bytes()
    padded = (-len(data)) % PAGE_SIZE
    if padded:
        target.write_bytes(data + b"\0" * padded)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        target = sys.argv[1]
        main(target)
        pad_to_page(target)
    elif len(sys.argv) == 3 and sys.argv[1] == "--tok":
        target = sys.argv[2]
        main_tok(target)
        pad_to_page(target)
    elif len(sys.argv) == 3 and sys.argv[1] == "--dsv4":
        target = sys.argv[2]
        main_dsv4(target)
        pad_to_page(target)
    elif len(sys.argv) == 3 and sys.argv[1] == "--qwen2moe":
        target = sys.argv[2]
        main_qwen2moe(target)
        pad_to_page(target)
    elif len(sys.argv) == 3 and sys.argv[1] == "--gptneox":
        target = sys.argv[2]
        main_gptneox(target)
        pad_to_page(target)
    elif len(sys.argv) == 3 and sys.argv[1] == "--bpe":
        target = sys.argv[2]
        main_bpe(target)
        pad_to_page(target)
    else:
        raise SystemExit(__doc__)
