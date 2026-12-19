import sys, numpy as np, gguf
path=sys.argv[1]
rng=np.random.default_rng(21)
def r(*shape): return (rng.standard_normal(shape)*0.1).astype(np.float32)
V,E,H,KV,L=32,16,2,1,2
Q,KV_RANK,K_ROPE,K_MLA,V_MLA=4,8,4,8,8
NFF,FFEXP,NSH,NEXP,USED=16,8,1,2,1
arch='deepseek2'
w=gguf.GGUFWriter(path,arch=arch,use_temp_file=False)
w.add_vocab_size(V)
w.add_context_length(64)
w.add_embedding_length(E)
w.add_block_count(L)
w.add_feed_forward_length(NFF)
w.add_head_count(H)
w.add_head_count_kv(KV)
w.add_rope_freq_base(10000.0)
w.add_layer_norm_rms_eps(1e-5)
w.add_uint32(f'{arch}.leading_dense_block_count',1)
w.add_uint32(f'{arch}.attention.q_lora_rank',Q)
w.add_uint32(f'{arch}.attention.kv_lora_rank',KV_RANK)
w.add_uint32(f'{arch}.attention.key_length_mla',K_MLA)
w.add_uint32(f'{arch}.attention.value_length_mla',V_MLA)
w.add_uint32(f'{arch}.rope.dimension_count',K_ROPE)
w.add_uint32(f'{arch}.attention.key_length',KV_RANK+K_ROPE)
w.add_uint32(f'{arch}.attention.value_length',KV_RANK)
w.add_uint32(f'{arch}.expert_feed_forward_length',FFEXP)
w.add_uint32(f'{arch}.expert_shared_count',NSH)
w.add_uint32(f'{arch}.expert_count',NEXP)
w.add_uint32(f'{arch}.expert_used_count',USED)
w.add_float32(f'{arch}.expert_weights_scale',1.0)
w.add_bool(f'{arch}.expert_weights_norm',False)
w.add_uint32(f'{arch}.expert_gating_func',1)
w.add_tokenizer_model('llama')
tokens=[f'tok{i}' for i in range(V)]; tokens[0],tokens[1],tokens[2]='<unk>','<s>','</s>'
w.add_token_list(tokens); w.add_token_scores([0.0]*V); w.add_token_types([2,3,3]+[1]*(V-3))
w.add_bos_token_id(1); w.add_eos_token_id(2); w.add_unk_token_id(0)
w.add_tensor('token_embd.weight',r(V,E))
w.add_tensor('output_norm.weight',r(E))
w.add_tensor('output.weight',r(V,E))
q_nope=K_MLA-K_ROPE
for i in range(L):
 p=f'blk.{i}.'
 w.add_tensor(p+'attn_norm.weight',r(E))
 w.add_tensor(p+'attn_q_a_norm.weight',r(Q))
 w.add_tensor(p+'attn_kv_a_norm.weight',r(KV_RANK))
 w.add_tensor(p+'attn_q_a.weight',r(Q,E))
 w.add_tensor(p+'attn_q_b.weight',r(H*K_MLA,Q))
 w.add_tensor(p+'attn_kv_a_mqa.weight',r(KV_RANK+K_ROPE,E))
 w.add_tensor(p+'attn_k_b.weight',r(H,KV_RANK,q_nope))
 w.add_tensor(p+'attn_v_b.weight',r(H,V_MLA,KV_RANK))
 w.add_tensor(p+'attn_output.weight',r(E,H*V_MLA))
 w.add_tensor(p+'ffn_norm.weight',r(E))
 if i==0:
  w.add_tensor(p+'ffn_gate.weight',r(NFF,E))
  w.add_tensor(p+'ffn_up.weight',r(NFF,E))
  w.add_tensor(p+'ffn_down.weight',r(E,NFF))
 else:
  w.add_tensor(p+'ffn_gate_inp.weight',r(NEXP,E))
  w.add_tensor(p+'ffn_down_exps.weight',r(NEXP,E,FFEXP))
  w.add_tensor(p+'ffn_up_exps.weight',r(NEXP,FFEXP,E))
  w.add_tensor(p+'ffn_gate_exps.weight',r(NEXP,FFEXP,E))
  shexp=FFEXP*NSH
  w.add_tensor(p+'ffn_gate_shexp.weight',r(shexp,E))
  w.add_tensor(p+'ffn_up_shexp.weight',r(shexp,E))
  w.add_tensor(p+'ffn_down_shexp.weight',r(E,shexp))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print('wrote',path)
