import sys, ctypes, numpy as np, gguf
from gguf.constants import GGMLQuantizationType as QT
import os
llama_dir=os.environ.get('FORGE_LLAMA_DIR','/var/tmp/forge-toolchain/native-r1211')
lib=ctypes.CDLL(os.path.join(llama_dir,'build-cuda','bin','libggml-base.so'))
lib.ggml_row_size.argtypes=[ctypes.c_int,ctypes.c_int64]; lib.ggml_row_size.restype=ctypes.c_size_t
lib.ggml_quantize_chunk.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_void_p]
lib.ggml_quantize_chunk.restype=ctypes.c_size_t
path=sys.argv[1]
rng=np.random.default_rng(31)
def rand(*shape): return (rng.standard_normal(shape)*0.1).astype(np.float32)
V,E,H,KV_HEAD,N_LAYER,FF,CTX=32,256,4,2,2,256,64
FF_EXP,FF_SHEXP,N_EXP,N_USED=32,32,4,2
HEAD_DIM=E//H; KV_DIM=KV_HEAD*HEAD_DIM
w=gguf.GGUFWriter(path,arch='qwen2moe',use_temp_file=False)
w.add_vocab_size(V); w.add_context_length(CTX); w.add_embedding_length(E); w.add_block_count(N_LAYER)
w.add_feed_forward_length(FF); w.add_head_count(H); w.add_head_count_kv(KV_HEAD); w.add_rope_freq_base(10000.0); w.add_layer_norm_rms_eps(1e-5)
w.add_uint32('qwen2moe.expert_feed_forward_length',FF_EXP)
w.add_uint32('qwen2moe.expert_shared_feed_forward_length',FF_SHEXP)
w.add_uint32('qwen2moe.expert_count',N_EXP); w.add_uint32('qwen2moe.expert_used_count',N_USED); w.add_uint32('qwen2moe.expert_shared_count',1)
w.add_float32('qwen2moe.expert_weights_scale',1.0); w.add_bool('qwen2moe.expert_weights_norm',False)
w.add_tokenizer_model('llama')
tokens=[f'tok{i}' for i in range(V)]; tokens[0],tokens[1],tokens[2]='<unk>','<s>','</s>'
w.add_token_list(tokens); w.add_token_scores([0.0]*V); w.add_token_types([2,3,3]+[1]*(V-3))
w.add_token_merges(['t o','k e','t o k']); w.add_bos_token_id(1); w.add_eos_token_id(2); w.add_unk_token_id(0)
def add_quant(name, arr, qtype):
    a=np.ascontiguousarray(arr.astype(np.float32))
    ne0=a.shape[-1]; nrows=a.size//ne0
    row=lib.ggml_row_size(int(qtype),ne0)
    out=np.empty((nrows,row),dtype=np.uint8)
    n=lib.ggml_quantize_chunk(int(qtype),a.ctypes.data,out.ctypes.data,0,nrows,ne0,None)
    assert n==out.nbytes,(name,n,out.nbytes)
    q=out.reshape(a.shape[:-1]+(row,))
    w.add_tensor(name, q, raw_shape=q.shape, raw_dtype=qtype)
    print(name,qtype.name,arr.shape,q.shape,q.dtype,q.nbytes)
w.add_tensor('token_embd.weight',rand(V,E)); w.add_tensor('output_norm.weight',rand(E)); w.add_tensor('output.weight',rand(V,E))
for i in range(N_LAYER):
 p=f'blk.{i}.'
 w.add_tensor(p+'attn_norm.weight',rand(E))
 w.add_tensor(p+'attn_q.weight',rand((H*HEAD_DIM)//H*H,E) if False else rand(H*HEAD_DIM,E))
 w.add_tensor(p+'attn_k.weight',rand(KV_DIM,E)); w.add_tensor(p+'attn_v.weight',rand(KV_DIM,E))
 w.add_tensor(p+'attn_q.bias',rand(H*HEAD_DIM)); w.add_tensor(p+'attn_k.bias',rand(KV_DIM)); w.add_tensor(p+'attn_v.bias',rand(KV_DIM))
 w.add_tensor(p+'attn_output.weight',rand(E,H*HEAD_DIM))
 w.add_tensor(p+'ffn_norm.weight',rand(E)); w.add_tensor(p+'ffn_gate_inp.weight',rand(N_EXP,E))
 add_quant(p+'ffn_gate_exps.weight',rand(N_EXP,FF_EXP,E),QT.Q4_K)
 add_quant(p+'ffn_up_exps.weight',rand(N_EXP,FF_EXP,E),QT.Q4_K)
 add_quant(p+'ffn_down_exps.weight',rand(N_EXP,E,FF_EXP),QT.Q8_0 if i==0 else QT.Q5_0)
 w.add_tensor(p+'ffn_gate_inp_shexp.weight',rand(E))
 w.add_tensor(p+'ffn_gate_shexp.weight',rand(FF_SHEXP,E)); w.add_tensor(p+'ffn_up_shexp.weight',rand(FF_SHEXP,E)); w.add_tensor(p+'ffn_down_shexp.weight',rand(E,FF_SHEXP))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print('wrote',path)
