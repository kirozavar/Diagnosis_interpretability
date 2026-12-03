"""Fixed-query digit-key contrast and targeted writer nomination for 1B."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from read import Hook,load_rows,pack,load,write

def head_select(s):return tuple(map(int,s.split(':')))
def order_pairs(R,kind,cohort):
    r=[r for r in R if r['condition']=='C' and r['cohort']==cohort and r['family']==kind]
    d={ (v['lang'],v['template'],v['order'],v['digit_order'],v['drug']):v for v in r}
    return [(v,d[v['lang'],v['template'],1-v['order'],v['digit_order'],v['drug']]) for v in r if (v['lang'],v['template'],1-v['order'],v['digit_order'],v['drug']) in d and v['template']%2==v['digit_order']]

class StopAfterKeys(Exception):pass
def captures(model,rows,matcher,need_grad=False,patch=None):
    ml,mh=matcher
    ids,mask,pos,ofs=pack(rows); B,T=ids.shape
    ii=torch.arange(B)
    digit=torch.as_tensor(np.array([r['digits'] for r in rows])+ofs[:,None])
    tslot=torch.as_tensor([r['target_slot'] for r in rows]);rival=1-tslot
    parts={}; kv={}; handles=[]
    with Hook() as h:
        for l,block in enumerate(model.model.layers):
            if l>=ml:break
            def tap(_m, inp,l=l):
                x=inp[0]
                if patch is not None and l==patch[0]:
                    x=x.clone(); hh=patch[1]; start,end=hh*256,(hh+1)*256
                    x[ii[:,None],digit,start:end]=patch[2].to(x.dtype)
                if need_grad:x.retain_grad()
                parts[l]=x
                return (x,) if patch is not None and l==patch[0] else None
            handles.append(block.self_attn.o_proj.register_forward_pre_hook(tap))
        def attn(m,q,k,v,mask,kw):
            if m.layer_idx!=ml:return
            kv['q']=q[:,mh,-1].detach().float()
            d=k[:,0][ii[:,None],digit].float()
            kv['k']=d
            raise StopAfterKeys
        h.fn=attn
        try:
            if need_grad:
                emb=model.model.embed_tokens(ids).detach().requires_grad_()
                try:model.model(inputs_embeds=emb,attention_mask=mask,position_ids=pos,use_cache=False)
                except StopAfterKeys:pass
                q=kv['q']; k=kv['k']
                z=(q*(k[ii,tslot]-k[ii,rival])).sum(-1)*model.model.layers[ml].self_attn.scaling
                z.sum().backward()
            else:
                with torch.no_grad():
                    try:model.model(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False)
                    except StopAfterKeys:pass
        finally:
            for t in handles:t.remove()
    obs=[]
    for l,x in parts.items():
        obs.append((x.detach()[ii[:,None],digit].reshape(B,2,4,256).float(),
                    x.grad.detach()[ii[:,None],digit].reshape(B,2,4,256).float() if need_grad else None))
    return kv['q'],kv['k'].detach(),obs

def main(a):
    model,tok=load(a.assets,a.threads,'bfloat16')
    for p in model.parameters():p.requires_grad_(False)
    gate=list(csv.DictReader(open(a.gate)))
    eligible=set()
    for r in gate:
        if r['shot']==str(a.shot) and r['above_reference']=='True' and r['condition']=='C' and r['family']==a.family and r['cohort']==a.cohort:
            eligible.add((r['cohort'],r['lang'],int(r['shot']),r['condition'],r['family']))
    R=load_rows(a.inputs,tok,a.archive,a.original,eligible,4)
    pairs=order_pairs(R,a.family,a.cohort)
    assert pairs
    for v,w in pairs:
        assert len(v['ids'])==len(w['ids']) and v['digits']==w['digits'] and v['target_slot']==1-w['target_slot']
    pairs.sort(key=lambda t:(t[0]['lang'],t[0]['template'],t[0]['source_id']))
    scale=model.model.layers[a.matcher[0]].self_attn.scaling
    a.out.mkdir(parents=True,exist_ok=True)
    stats=[];allpoints=[];pieces=[]
    for i in range(0,len(pairs),a.batch):
        group=pairs[i:i+a.batch]; rr,dd=map(list,zip(*group))
        q0,k0,out0=captures(model,rr,a.matcher,True)
        q1,k1,out1=captures(model,dd,a.matcher)
        s=torch.as_tensor([r['target_slot'] for r in rr]); ii=torch.arange(len(rr))
        M=lambda k:(q0*(k[ii,s]-k[ii,1-s])).sum(-1)*scale
        v0,v1=M(k0),M(k1)
        for j,r in enumerate(rr):
            allpoints.append(dict(id=r['id'],lang=r['lang'],frame=r['template'],note_id=r['note_id'],cohort=r['cohort'],family=r['family'],target_slot=r['target_slot'],clean_key_margin=float(v0[j]),swapped_key_margin=float(v1[j]),digit_key_shift=float(v0[j]-v1[j])))
        for l,((z0,g),(z1,_)) in enumerate(zip(out0,out1)):
            k=((z0-z1)*g).sum((1,3))
            for j,r in enumerate(rr):
                for h in range(k.shape[1]):stats.append(dict(id=r['id'],lang=r['lang'],frame=r['template'],layer=l,head=h,pred=float(k[j,h])))
        pieces.append((rr,dd,out1,q0,s,v0,v1))
        print('key screen',i+len(rr),'/',len(pairs),flush=True)
    write(a.out/'summary_per_prompt.csv',allpoints);write(a.out/'writer_screen.csv',stats)
    ranking=[]
    for l in range(a.matcher[0]):
        for h in range(4):
            zz=[r['pred'] for r in stats if r['layer']==l and r['head']==h and r['frame']%2==0]
            ranking.append((float(np.mean(zz)),l,h))
    ranking.sort(reverse=True)
    select=ranking[:3]
    checks=[]
    for pp in pieces:
        rr,dd,out1,q0,s,v0,v1=pp
        ix=torch.as_tensor([j for j,r in enumerate(rr) if r['template']%2==1],dtype=torch.long)
        if not len(ix):continue
        rsub=[rr[j] for j in ix.tolist()]
        for _,l,h in select:
            _,k,_=captures(model,rsub,a.matcher,patch=(l,h,out1[l][0][ix,:,h]))
            ii=torch.arange(len(rsub));sl=s[ix]
            v=(q0[ix]*(k[ii,sl]-k[ii,1-sl])).sum(-1)*scale
            for j,r in enumerate(rsub):
                checks.append(dict(id=r['id'],lang=r['lang'],frame=r['template'],layer=l,head=h,clean=float(v0[ix][j]),name_swap=float(v1[ix][j]),head_patch=float(v[j]),causal_shift=float(v0[ix][j]-v[j])))
    write(a.out/'writer_exact_holdout.csv',checks)
    (a.out/'audit.json').write_text(json.dumps({'matcher':a.matcher,'pairs':len(pairs),'ranking':ranking[:10],'selected':select,'note':'forward name-order transplant with fixed read query; gradient ranked even frames; exact odd frames'},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,default=Path('scale-binding/assets'));p.add_argument('--inputs',type=Path,default=Path('scale-binding/data/inputs.json'));p.add_argument('--archive',type=Path,default=Path('scale-binding/data/reference/factorial_inputs.json'))
    p.add_argument('--original',type=Path,default=Path('binding-shortcuts/data/inputs.json'));p.add_argument('--gate',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--matcher',type=head_select,required=True)
    p.add_argument('--threads',type=int,default=3);p.add_argument('--batch',type=int,default=8);p.add_argument('--shot',type=int,default=0);p.add_argument('--family',default='clause');p.add_argument('--cohort',default='original');main(p.parse_args())
