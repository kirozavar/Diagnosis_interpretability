"""Sensitivity analysis: gain of the isolated head's normalized residual write.
Instead of rescaling the native attention mixture, preserve the native branch RMS.
"""
import argparse
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as H,numpy_helper as NH,TensorProto as T
def build(src,dst):
    m=onnx.load(src); g=m.graph
    for layer,head in [(9,2),(12,1)]:
        p=f'/model/layers.{layer}'
        nd={n.name:n for n in g.node}
        op=nd[p+'/self_attn/o_proj/MatMul'];res=nd[p+'/Add']
        scale=nd[p+'/post_attention_layernorm/Div']; norm=nd[p+'/post_attention_layernorm/Mul_1']
        assert res.input[1]==norm.output[0]
        g.input.append(H.make_tensor_value_info(f'gain_{layer}',T.FLOAT,['B','T',4,1]))
        W=NH.to_array(next(a for a in g.initializer if a.name==op.input[1]))
        key=f'g{layer}_'
        def add(n,x):g.initializer.append(NH.from_array(np.asarray(x),key+n));return key+n
        h=add('head',np.array(head,np.int64));cols=add('cols',np.arange(head*256,(head+1)*256,dtype=np.int64))
        w=add('out_proj',W[head*256:(head+1)*256].copy());one=add('one',np.array(1.,np.float32))
        insert=[
           H.make_node('Gather',[op.input[0],cols],[key+'value'],axis=2),
           H.make_node('MatMul',[key+'value',w],[key+'projected']),
           H.make_node('Gather',[f'gain_{layer}',h],[key+'gain'],axis=2),
           H.make_node('Sub',[key+'gain',one],[key+'delta_gain']),
           H.make_node('Mul',[key+'projected',scale.output[0]],[key+'rescaled']),
           H.make_node('Mul',[key+'rescaled',norm.input[1]],[key+'head_write']),
           H.make_node('Mul',[key+'head_write',key+'delta_gain'],[key+'delta']),
           H.make_node('Add',[norm.output[0],key+'delta'],[key+'new_branch'])
        ]
        res.input[1]=key+'new_branch'
        base=next(i for i,n in enumerate(g.node) if n.name==res.name)
        for i,k in enumerate(insert):g.node.insert(base+i,k)
    lm=g.node[-1];assert lm.name=='/lm_head/MatMul'
    g.initializer.append(NH.from_array(np.array(-1,np.int64),'final_query_index'))
    h=lm.input[0];lm.input[0]='gain_last_hidden'
    g.node.insert(len(g.node)-1,H.make_node('Gather',[h,'final_query_index'],[lm.input[0]],axis=1))
    v=next(x for x in g.output if x.name=='logits');v.type.tensor_type.shape.dim.pop(1)
    temp=dst.with_suffix('.tmp.onnx')
    onnx.save(m,temp);temp.rename(dst)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',type=Path);p.add_argument('graph',type=Path);a=p.parse_args();build(a.model,a.graph)
