"""Block focal LxHy digit attention to rival name only; true greedy C outcomes."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from transformers import DynamicCache
from transformers.models.gemma3 import modeling_gemma3 as gm
from read import load,ids_for,write
from steer import pack
from cross import rows_for,lh
from run_gate import parse

@torch.inference_mode()
def batch(model,tok,R,writer,mode,limit):
    ly,hd=writer
    raw=[r['ids'][:-1] for r in R]
    ids,am=pack(raw);B,T=ids.shape
    off=np.array([T-len(r) for r in raw]);pp=(am.cumsum(1)-1).clamp(min=0)
    target=[rr['digits'][0]+off[i] for i,rr in enumerate(R)]
    sources=[]
    for i,r in enumerate(R):
        own,rv=r['names']
        assert max(own+rv)<r['digits'][0]
        if mode=='rival':n=rv
        elif mode=='owner':n=own
        elif mode=='nearby':
            legal=set(range(max(1,min(own)-5),r['digits'][0]))-set(own+rv)
            n=sorted(legal,key=lambda t:(min(abs(q-t) for q in rv),-t))[:len(rv)]
            assert len(n)==len(rv)
        else:n=[]
        sources.append([j+off[i] for j in n])
    native=gm.ALL_ATTENTION_FUNCTIONS['sdpa']
    def wrapped(module,q,k,v,mask,**kw):
        if module.layer_idx!=ly or mode=='clean':return native(module,q,k,v,mask,**kw)
        if mask is None:
            ix=torch.arange(T)
            mask=((ix[None,:]<=ix[:,None])[None,None]&am[:,None,None,:].bool())
        mask=mask.expand(B,4,T,T).clone()
        for i,j in enumerate(target):
            mask[i,hd,j,sources[i]]=False if mask.dtype==torch.bool else torch.finfo(mask.dtype).min
        return native(module,q,k,v,mask,**kw)
    gm.ALL_ATTENTION_FUNCTIONS.register('sdpa',wrapped)
    try:out=model(input_ids=ids,attention_mask=am,position_ids=pp,use_cache=True,past_key_values=DynamicCache(config=model.config),logits_to_keep=1)
    finally:gm.ALL_ATTENTION_FUNCTIONS.register('sdpa',native)
    gs=[[] for _ in R];done=[False]*B;next_pos=am.sum(1,keepdim=True);first=out.logits[:,-1].argmax(1);seq=first
    dig_margin=[None]*B
    for s in range(limit):
        for j,t in enumerate(seq.tolist()):
            if done[j]:continue
            if t==1:done[j]=True;continue
            gs[j].append(t)
            if '\n' in tok.decode(gs[j],skip_special_tokens=True).lstrip('\n'):done[j]=True
        if all(done) or s+1==limit:break
        am=torch.cat([am,torch.ones_like(next_pos)],1)
        out=model(input_ids=seq[:,None],attention_mask=am,position_ids=next_pos,use_cache=True,past_key_values=out.past_key_values,logits_to_keep=1)
        if s==0:
            for j,r in enumerate(R):
                if int(first[j])!=tok.token_to_id('▁'):continue
                k=r['target_slot'];d=r['amounts'];a,b=[tok.token_to_id(str(d[q])) for q in (k,1-k)]
                dig_margin[j]=float(out.logits[j,-1,a].float()-out.logits[j,-1,b].float())
        seq=out.logits[:,-1].argmax(1);next_pos+=1
    ans=[]
    for j,r in enumerate(R):
        text=tok.decode(gs[j],skip_special_tokens=True);m,u,*_=parse(text)
        ans.append(dict(id=r['id'],note_id=r['note_id'],lang=r['lang'],frame=r['template'],target_slot=r['target_slot'],mode=mode,greedy=text,exact=m==r['amount'] and u==r['unit'],target_margin=dig_margin[j]))
    return ans
def main(a):
    model,tok=load(a.assets,a.threads,'bfloat16')
    # The same frozen clause cases are retained for the writer’s causal tests.
    R=rows_for(a,tok);R.sort(key=lambda r:(r['lang'],len(r['ids']),r['id']))
    if a.frames:
        R=[r for r in R if r['template'] in a.frames]
    a.out.mkdir(parents=True,exist_ok=True)
    records=[]
    for i in range(0,len(R),a.batch):
        rr=R[i:i+a.batch]
        for mode in ('clean','rival','owner','nearby'):records.extend(batch(model,tok,rr,a.writer,mode,a.max_new))
        print('rival behavior',i+len(rr),'/',len(R),flush=True)
    write(a.out/'per_prompt.csv',records)
    summ=[]
    for lang in ('en','bg'):
        for k in ('clean','rival','owner','nearby'):
            z=[r for r in records if r['lang']==lang and r['mode']==k]
            d=defaultdict(list)
            for r in z:d[r['note_id']].append(r)
            assert all(len(rr)==2 for rr in d.values())
            summ.append(dict(lang=lang,mode=k,n_notes=len(d),both_correct=sum(all(r['exact'] for r in rr) for rr in d.values()),
                first_correct=sum(r['exact'] for r in z if r['target_slot']==0),second_correct=sum(r['exact'] for r in z if r['target_slot']==1),
                second_mean_margin=float(np.mean([r['target_margin'] for r in z if r['target_slot']==1 and r['target_margin'] is not None]))))
    write(a.out/'summary.csv',summ)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,default=Path('scale-binding/assets'));p.add_argument('--inputs',type=Path,default=Path('scale-binding/data/inputs.json'));p.add_argument('--archive',type=Path,default=Path('scale-binding/data/reference/factorial_inputs.json'))
    p.add_argument('--original',type=Path,default=Path('binding-shortcuts/data/inputs.json'));p.add_argument('--out',type=Path,required=True);p.add_argument('--writer',type=lh,required=True)
    p.add_argument('--all-variants',action='store_true');p.add_argument('--threads',type=int,default=3);p.add_argument('--batch',type=int,default=16);p.add_argument('--max-new',type=int,default=10);p.add_argument('--frames',type=int,nargs='+');p.add_argument('--cohort',default='original');main(p.parse_args())
