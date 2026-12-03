"""Export raw HF-layout weights from the verified FP32 ONNX graph."""
import sys
from pathlib import Path
import numpy as np
import onnx
from onnx.numpy_helper import to_array
src=Path(sys.argv[1])
out=Path(sys.argv[2])
out.mkdir(parents=True,exist_ok=True)
m=onnx.load(src)
nodes={n.name:n for n in m.graph.node}
initializers={i.name:i for i in m.graph.initializer}
def save(key,val):
    np.save(out/(key+'.npy'),val,allow_pickle=False)
def lookup(node,op):
    n=nodes[node]
    assert n.op_type==op,(node,n.op_type)
    return to_array(initializers[n.input[1]])
emb=to_array(initializers['model.embed_tokens.weight'])
# The logit projection uses tied token embeddings.
np.testing.assert_array_equal(lookup('/lm_head/MatMul','MatMul').T,emb)
save('model.embed_tokens.weight',emb)
del emb
save('model.norm.weight',lookup('/model/norm/Mul_1','Mul')-1)
for l in range(18):
    p=f'model.layers.{l}'
    graph='/'+p.replace('.', '/', 1)
    for name in ['input_layernorm','post_attention_layernorm','pre_feedforward_layernorm','post_feedforward_layernorm','self_attn/q_norm','self_attn/k_norm']:
        save(f'{p}.{name.replace("/",".")}.weight',lookup(f'{graph}/{name}/Mul_1','Mul')-1)
    for name in ['self_attn/q_proj','self_attn/k_proj','self_attn/v_proj','self_attn/o_proj','mlp/gate_proj','mlp/up_proj','mlp/down_proj']:
        save(f'{p}.{name.replace("/",".")}.weight',np.ascontiguousarray(lookup(f'{graph}/{name}/MatMul','MatMul').T))
