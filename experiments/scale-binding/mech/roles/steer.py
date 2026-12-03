"""Non-oracle query-centered head gain on qualified 1B clause notes."""
import argparse,copy,csv,json,re,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from transformers import DynamicCache
from read import load,ids_for,write
from run_gate import parse
TAGS={'en':('Note: ','\nMedicine: '),'bg':('Извлечение: ','\nЛекарство: ')}
LEX={'en':['aspirin','metformin','heparin'],'bg':['аспирин','метформин','хепарин']}
def prep(tok,r):
    tag,cue=TAGS[r['lang']]
    stem,suffix=r['prompt'].rsplit(cue,1); q,tail=suffix.split('\n',1)
    note=stem.rsplit('\n'+tag,1)[-1]
    names=[v for v in LEX[r['lang']] if re.search(r'(?<!\w)'+re.escape(v)+r'(?!\w)',note,re.I)]
    assert q.casefold() in names
    stems={x:tuple(ids_for(tok,stem+cue+(q if x==q.casefold() else x)+'\n'+tail+' ')) for x in names}
    exact=tuple(ids_for(tok,r['prompt']+' '));raw=tuple(ids_for(tok,r['prompt']))
    assert stems[q.casefold()]==exact and exact[:-1]==raw and all(len(z)==len(exact) for z in stems.values())
    assert exact[-1]==tok.token_to_id('▁')
    return raw,exact,list(stems.values())
def pack(x):
    b=len(x);t=max(map(len,x))
    ids=torch.zeros(b,t,dtype=torch.long);mask=torch.zeros_like(ids)
    for i,z in enumerate(x):
        ids[i,-len(z):]=torch.tensor(z)
        mask[i,-len(z):]=1
    return ids,mask
def grouped_by_length(keys,n):
    groups=defaultdict(list)
    for key in keys:groups[len(key)].append(key)
    for _,v in sorted(groups.items()):
        for i in range(0,len(v),n):yield v[i:i+n]

@torch.inference_mode()
def run(a,model,tok,R):
    layer,head=map(int,a.head.split(':'))
    op=model.model.layers[layer].self_attn.o_proj
    sl=slice(head*256,(head+1)*256)
    cells={}
    for r in R:
        cells[r['id']]=prep(tok,r)
    active=sorted({k for _,_,vs in cells.values() for k in vs})
    values={}
    for batch in grouped_by_length(active,a.batch):
        obs={}
        def tap(m,inp):obs['v']=inp[0][:,-1,sl].float().clone()
        h=op.register_forward_pre_hook(tap)
        try:
            ii,am=pack(batch)
            model.model(input_ids=ii,attention_mask=am,position_ids=(am.cumsum(1)-1).clamp(min=0),use_cache=False)
        finally:h.remove()
        values.update(zip(batch,obs['v']))
    print('calibrated',len(values),flush=True)
    data=[];records=[]
    for r in R:
        raw,exact,vs=cells[r['id']]
        vv=torch.stack([values[k] for k in vs])
        delta=values[exact]-vv.mean(0)
        data.append((r,raw,delta,len(vs)))
    for i in range(0,len(data),a.batch):
        b=data[i:i+a.batch]; rr,z,d,names=zip(*b);dd=torch.stack(d)
        ids,mask=pack(z);pos=mask.cumsum(-1)-1
        z0=model(input_ids=ids,attention_mask=mask,position_ids=pos.clamp(min=0),use_cache=True,past_key_values=DynamicCache(config=model.config),logits_to_keep=1)
        native_first=z0.logits[:,-1].argmax(1);actual_on=native_first==tok.token_to_id('▁')
        for gain in a.gains:
            cache=copy.deepcopy(z0.past_key_values)
            gs=[[] for _ in b]; done=[False]*len(b)
            x=native_first;mp=mask;pp=mask.sum(-1,keepdim=True);pn=None
            for step in range(a.max_new):
                for j,t in enumerate(x.tolist()):
                    if done[j]:continue
                    if t==1:done[j]=True;continue
                    gs[j].append(t)
                    if '\n' in tok.decode(gs[j],skip_special_tokens=True).lstrip('\n'):done[j]=True
                if all(done) or step+1==a.max_new:break
                mp=torch.cat([mp,torch.ones_like(pp)],1)
                def patch(m,inp):
                    z=inp[0].clone()
                    z[:,-1,sl]=(z[:,-1,sl].float()+actual_on[:,None]*(gain-1.)*dd).to(z.dtype)
                    return (z,)
                handle=op.register_forward_pre_hook(patch) if step==0 and gain!=1 else None
                try:z1=model(input_ids=x[:,None],attention_mask=mp,position_ids=pp,use_cache=True,past_key_values=cache,logits_to_keep=1)
                finally:
                    if handle:handle.remove()
                if step==0:pn=z1.logits[:,-1].float()
                cache=z1.past_key_values;x=z1.logits[:,-1].argmax(1);pp=pp+1
            for j,r in enumerate(rr):
                generation=tok.decode(gs[j],skip_special_tokens=True);m,u,*_=parse(generation)
                c=r['amounts'];expected=r['target_slot']
                dm=float(pn[j,tok.token_to_id(str(c[expected]))]-pn[j,tok.token_to_id(str(c[1-expected]))]) if pn is not None else None
                records.append({k:r[k] for k in ('id','note_id','lang','cohort','condition','family','shot','template','target_slot')} |
                    dict(gain=gain,n_names=names[j],natively_steered=bool(actual_on[j]),centered_norm=float(dd[j].norm()),amount=r['amount'],raw_output=generation,exact=m==r['amount'] and u==r['unit'],target_margin=dm))
        write(a.out/'per_prompt.csv',records)
        print('steer',i+len(b),'/',len(R),flush=True)
    ss=defaultdict(list)
    for r in records:ss[r['cohort'],r['lang'],r['condition'],r['family'],r['gain']].append(r)
    rows=[]
    for (co,l,c,f,g),z in sorted(ss.items()):
        nn=defaultdict(list)
        for r in z:nn[r['note_id']].append(r)
        assert all(len(rr)==2 for rr in nn.values())
        rows.append(dict(cohort=co,lang=l,condition=c,family=f,gain=g,n_notes=len(nn),both_exact=sum(all(r['exact'] for r in rr) for rr in nn.values()),native_space=sum(r['natively_steered'] for r in z),mean_second_margin=float(np.mean([r['target_margin'] for r in z if r['target_slot']==1]))))
    write(a.out/'summary.csv',rows)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,default=Path('scale-binding/assets'));p.add_argument('--inputs',type=Path,default=Path('scale-binding/data/inputs.json'));p.add_argument('--gate',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--head',required=True)
    p.add_argument('--threads',type=int,default=3);p.add_argument('--batch',type=int,default=24);p.add_argument('--max-new',type=int,default=10);p.add_argument('--gains',type=float,nargs='+',default=[1,2,3,5,8]);a=p.parse_args()
    model,tok=load(a.assets,a.threads,'bfloat16')
    eligible={(r['cohort'],r['lang'],r['family']) for r in csv.DictReader(open(a.gate)) if r['shot']=='0' and r['condition']=='C' and r['family']=='clause' and r['above_reference']=='True'}
    R=[r for r in json.loads(a.inputs.read_text()) if r['condition']=='C' and r['shot']==0 and (r['cohort'],r['lang'],r['family']) in eligible]
    assert R
    a.out.mkdir(parents=True,exist_ok=True)
    run(a,model,tok,R)
