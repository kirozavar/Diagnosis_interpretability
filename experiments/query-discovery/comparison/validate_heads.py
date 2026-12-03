"""Finite other-query head-output patches on held-out A/C prompt frames."""
import argparse,csv,json,re,sys
from itertools import groupby
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'eap'))
from torch_replay import Model

def raw_input(r):
    for k in ('answer','prompt','note'):
        if k in r:return r[k]
    return None

def eval_batch(model,b,specs):
    B=len(b);T=max(len(r['ids']) for r in b); i=torch.arange(B); peer=i^1
    ids=torch.zeros(B,T,dtype=torch.long);mask=torch.zeros_like(ids,dtype=torch.bool)
    starts=[]; ends=[]; qp=[]
    for j,r in enumerate(b):
        n=len(r['ids']);ids[j,:n]=torch.tensor(r['ids']);mask[j,:n]=True
        starts.append(min(r['query_positions']));ends.append(n-1);qp.append(r['query_positions'])
    starts=torch.tensor(starts);ends=torch.tensor(ends)
    choice=torch.tensor([r['digit_ids'] for r in b])
    def mar(logits):return (logits[:,0]-logits[:,1]).numpy()
    z=model.forward(ids,mask,choice,capture=True,capture_resids=True)
    res={'clean':mar(z['logits'])}
    raw_suf=(torch.arange(T)[None]>=starts[:,None]) & mask
    assert torch.equal(raw_suf,raw_suf[peer])
    def location(role):
        if role in ('suffix','all_positions'):return raw_suf
        if role in ('answer','answer_space'):return torch.arange(T)[None]==ends[:,None]
        if role in ('cue','answer_colon'):return torch.arange(T)[None]==ends[:,None]-1
        if role in ('query','query_name'):
            where=torch.zeros_like(mask)
            for j,q in enumerate(qp):where[j,q]=True
            return where
        if role=='post_query':return raw_suf & ((ids==107)|(ids==108))
        if role=='answer_label':
            out=raw_suf & ~((ids==107)|(ids==108)) & (torch.arange(T)[None]<ends[:,None]-1)
            for j,q in enumerate(qp):out[j,q]=False
            return out
        if role=='note':return (torch.arange(T)[None]<starts[:,None]) & mask
        m=re.fullmatch(r'(start|end)([+-]\d+|0)',role)
        if m:
            offset=int(m[2]);pos=(starts if m[1]=='start' else ends)+offset
            return (torch.arange(T)[None]==pos[:,None]) & mask
        raise ValueError(role)
    for spec in specs:
        tag=spec['name']; by_layer={}; by_edge={}
        for l,h,role in spec.get('patch',[]):
            donor=z['heads'][l][peer,h]
            where=location(role)
            if role=='note':
                # Upstream note representations must be invariant to later query swaps.
                torch.testing.assert_close(donor[where],z['heads'][l][:,h][where],rtol=0,atol=0)
            by_layer.setdefault(l,[]).append((h,where,donor))
        for source,target,role in spec.get('edges',[]):
            if source=='embed':
                key=(-1,'embed',0)
            elif source.endswith('MLP'):
                key=(int(source[1:-3]),'mlp',0)
            else:
                l,h=map(int,re.fullmatch(r'L(\d+)H(\d+)',source).groups());key=(l,'head',h)
            if target=='final':
                key2=(model.n,'final');h=None
            elif target.endswith('.mlp'):
                key2=(int(target[1:-4]),'mlp');h=None
            else:
                l,h,kind=re.fullmatch(r'L(\d+)H(\d+)\.([qkv])',target).groups()
                key2=(int(l),kind);h=int(h)
            w=z['writers'][key]; where=location(role)
            delta=torch.where(where[...,None],w[peer]-w,0.0)
            by_edge.setdefault(key2,[]).append((h,delta))
        def patch(kind,layer,x):
            if kind=='head' and layer in by_layer:
                y=x.clone()
                for h,where,donor in by_layer[layer]:
                    y[:,h]=torch.where(where[...,None],donor,x[:,h])
                return y
            if (layer,kind) in by_edge:
                y=x.clone()
                for h,delta in by_edge[layer,kind]:
                    if h is None:y+=delta
                    else:y[:,h]+=delta
                return y
        patch.qkv_layers={layer for layer,kind in by_edge if kind in ('q','k','v')}
        start=min([*by_layer,*[layer for layer,_ in by_edge]])
        res[tag]=mar(model.forward(ids,mask,choice,patch=patch,start_layer=start,start_resid=z['resids'].get(start))['logits'])
    return [dict(id=r['id'],note_id=r['note_id'],lang=r['lang'],condition=r['condition'],frame=r['template'],target_slot=r['target_slot'],**{s:float(m[j]) for s,m in res.items()}) for j,r in enumerate(b)]

def report(zz,specs):
    out={}
    for (lang,cond),ys in groupby(sorted(zz,key=lambda r:(r['lang'],r['condition'],r['note_id'],r['target_slot'])),lambda r:(r['lang'],r['condition'])):
        duos=[list(rows) for _,rows in groupby(ys,lambda r:r['note_id'])]
        assert all(len(rr)==2 for rr in duos)
        full=np.array([a['clean']-b['clean'] for a,b in duos])
        ss={'n_notes':len(duos),'clean_switch_contrast':float(full.mean()),'clean_both_margin_positive':sum(a['clean']>0 and b['clean']<0 for a,b in duos)}
        for spec in specs:
            k=spec['name']
            c=np.array([((a['clean']-a[k])+(b[k]-b['clean']))/2 for a,b in duos])
            f=np.array([((a['clean']>0 and a[k]<0)+(b['clean']<0 and b[k]>0))/2 for a,b in duos])
            # No per-note division: near-zero clean gaps aren't stable denominators.
            ss[k]={'swap_toward_donor':float(c.mean()),'normalized_aggregate':float(c.mean()/full.mean()),'per_prompt_conditional_margin_flips':int(2*f.sum()),'paired_directions_positive':int((c>0).sum())}
        out[f'{lang}_{cond}']=ss
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--out',type=Path,required=True);p.add_argument('--controls',type=Path,required=True);p.add_argument('--frames',type=int,nargs='+',default=[4,5,6,7]);p.add_argument('--batch',type=int,default=16);p.add_argument('--threads',type=int,default=4);p.add_argument('--base',type=Path);a=p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cfg=json.loads((a.root/'layer-assets/config.json').read_text())
    model=Model(a.root/'query-discovery/model/weights',cfg)
    x=json.loads((a.root/'binding-shortcuts/data/inputs.json').read_text())
    x=[r for r in x if r['condition'] in ('A','C') and r['template'] in a.frames]
    x.sort(key=lambda r:(r['lang'],r['condition'],r['note_id'],r['target_slot']))
    assert all(r['note_id']==x[i^1]['note_id'] and len(r['ids'])==len(x[i^1]['ids']) for i,r in enumerate(x))
    specs=json.loads(a.controls.read_text()); rows=[]
    with torch.inference_mode():
        for i in range(0,len(x),a.batch):
            rows.extend(eval_batch(model,x[i:i+a.batch],specs)); print(len(rows),flush=True)
    if a.base:
        with a.base.open() as f: base={r['id']:(1 if int(r['target_slot'])==0 else -1)*float(r['forced_margin']) for r in csv.DictReader(f)}
        error=max(abs(base[r['id']]-r['clean']) for r in rows);assert error<2e-4,error
    else:error=None
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'per_prompt.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    s=report(rows,specs); (a.out/'summary.json').write_text(json.dumps({'max_onnx_error':error,'results':s,'frames':a.frames,'controls':specs},indent=2)); print(json.dumps(s,indent=2))
