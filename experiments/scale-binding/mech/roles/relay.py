"""Finite sender-write injection into only a matcher's query projection."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from read import load,write,pack
from cross import rows_for,lh

@torch.inference_mode()
def batch(model,tok,R,writer,matcher):
    wl,wh=writer;ml,mh=matcher
    assert wl<ml
    ids,am,pos,ofs=pack(R);B=len(R); j=torch.arange(B)
    peer=j^1
    assert all(R[i]['note_id']==R[i^1]['note_id'] for i in range(B))
    ob={}
    wblock=model.model.layers[wl]; mblock=model.model.layers[ml]
    sl=slice(wh*256,(wh+1)*256); qsl=slice(mh*256,(mh+1)*256)
    def head_pre(_m,inp):ob['head']=inp[0][:,-1,sl].detach().float()
    def whole_pre(_m,inp):ob['total']=inp[0][:,-1].detach().float()
    def res_pre(_m,inp):ob['m']=inp[0][:,-1].detach()
    def q_pre(_m,inp):ob['q_in']=inp[0][:,-1].detach()
    hs=[wblock.self_attn.o_proj.register_forward_pre_hook(head_pre),wblock.post_attention_layernorm.register_forward_pre_hook(whole_pre),
        mblock.input_layernorm.register_forward_pre_hook(res_pre),mblock.self_attn.q_proj.register_forward_pre_hook(q_pre)]
    did=torch.as_tensor([[tok.token_to_id(str(r['amounts'][s])) for s in [r['target_slot'],1-r['target_slot']]] for r in R])
    def forward():
        model_out=model.model(input_ids=ids,attention_mask=am,position_ids=pos,use_cache=False)
        last=model_out.last_hidden_state[:,-1].float()
        logits=(last[:,None]*model.lm_head.weight[did].float()).sum(-1)
        return logits[:,0]-logits[:,1]
    try:m0=forward()
    finally:
        for h in hs:h.remove()
    W=wblock.self_attn.o_proj.weight[:,sl].float()
    norm=wblock.post_attention_layernorm
    inv=torch.rsqrt(ob['total'].square().mean(-1,keepdim=True)+norm.eps)
    d=(ob['head']@W.T)*inv*(1.+norm.weight.float())
    raw=ob['m']; delta=d[peer]-d
    np.testing.assert_array_equal(mblock.input_layernorm(raw).float().numpy(),ob['q_in'].float().numpy())
    def patch(m,inp,out):
        r=out.clone()
        # Call functional linear to avoid reentering the hook.
        x=mblock.input_layernorm((raw.float()+delta).to(raw.dtype))
        bias=None if m.bias is None else m.bias[qsl]
        v0=torch.nn.functional.linear(ob['q_in'],m.weight[qsl],bias)
        v1=torch.nn.functional.linear(x,m.weight[qsl],bias)
        r[:,-1,qsl]=(out[:,-1,qsl].float()+(v1.float()-v0.float())).to(out.dtype)
        return r
    h=mblock.self_attn.q_proj.register_forward_hook(patch)
    try:m1=forward()
    finally:h.remove()
    return [dict(id=r['id'],lang=r['lang'],frame=r['template'],target_slot=r['target_slot'],clean=float(m0[i]),edge_swapped=float(m1[i]),edge_shift=float(m0[i]-m1[i]),full_query_shift=float(m0[i]+m0[i^1])) for i,r in enumerate(R)]
def main(a):
    model,tok=load(a.assets,a.threads,'bfloat16')
    R=rows_for(a,tok); R.sort(key=lambda r:(r['lang'],r['note_id'],r['target_slot']))
    a.out.mkdir(parents=True,exist_ok=True)
    records=[]
    for i in range(0,len(R),a.batch):
        records.extend(batch(model,tok,R[i:i+a.batch],a.writer,a.matcher));print('relay',i+len(R[i:i+a.batch]),'/',len(R),flush=True)
    write(a.out/'per_prompt.csv',records)
    summ={}
    for l in ('en','bg'):
        z=[r for r in records if r['lang']==l]
        summ[l]={k:float(np.mean([r[k] for r in z])) for k in ('edge_shift','full_query_shift')}
    (a.out/'summary.json').write_text(json.dumps({'writer':a.writer,'matcher':a.matcher,'by_language':summ},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,default=Path('scale-binding/assets'));p.add_argument('--inputs',type=Path,default=Path('scale-binding/data/inputs.json'));p.add_argument('--archive',type=Path,default=Path('scale-binding/data/reference/factorial_inputs.json'))
    p.add_argument('--original',type=Path,default=Path('binding-shortcuts/data/inputs.json'));p.add_argument('--out',type=Path,required=True);p.add_argument('--matcher',type=lh,required=True);p.add_argument('--writer',type=lh,required=True)
    p.add_argument('--all-variants',action='store_true');p.add_argument('--threads',type=int,default=3);p.add_argument('--batch',type=int,default=16);p.add_argument('--cohort',default='original');main(p.parse_args())
