"""Cross-language query × key compatibility and name-write overlap."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from read import Hook,load_rows,pack,load,write

def lh(s):return tuple(map(int,s.split(':')))
def rows_for(a,tok):
    eligible={(a.cohort,l,0,'C','clause') for l in ['en','bg']}
    R=load_rows(a.inputs,tok,a.archive,a.original,eligible,4)
    R=[r for r in R if r['condition']=='C' and r['cohort']==a.cohort and r['family']=='clause']
    return R if getattr(a,'all_variants',False) else [r for r in R if r['digit_order']==r['template']%2]
@torch.inference_mode()
def cap(model,R,matcher,writer):
    ml,mh=matcher;wl,wh=writer
    ids,mask,pos,off=pack(R)
    b=len(R);ii=torch.arange(b);d=torch.as_tensor(np.array([r['digits'] for r in R])+off[:,None])
    v={}
    lay=model.model.layers[ml].self_attn
    def qtap(m,inp,out):v['q_no_rope']=out[ii,mh,-1].detach().float()
    def ktap(m,inp,out):v['k_no_rope']=out[ii[:,None],0,d].detach().float()
    k1=lay.q_norm.register_forward_hook(qtap);k2=lay.k_norm.register_forward_hook(ktap)
    def attn(m,q,k,x,am,kw):
        if m.layer_idx==ml:
            v['matcher_q']=q[ii,mh,-1].float()
            v['matcher_k']=k[ii[:,None],0,d].float()
        if m.layer_idx==wl:
            qq=q[ii,wh,d[:,0]].float()
            score=torch.einsum('bd,btd->bt',qq,k[:,0].float())*m.scaling
            token_ix=torch.arange(score.shape[-1])
            score.masked_fill_(~(mask.bool() & (token_ix[None]<=d[:,0,None])),-torch.inf)
            w=score.softmax(-1)
            WO=m.o_proj.weight[:,wh*256:(wh+1)*256].float()
            vv=x[:,0].float()
            answer=[]
            for j,r in enumerate(R):
                item=[]
                for name in r['names']:
                    n=torch.as_tensor(np.asarray(name)+off[j])
                    mass=float(w[j,n].sum())
                    raw=(w[j,n,None]*vv[j,n]).sum(0)
                    vec=WO@raw
                    item.append((mass,vec))
                answer.append(item)
            v['writer']=answer
    with Hook() as h:
        h.fn=attn
        try:model.model(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False)
        finally:k1.remove();k2.remove()
    return [dict(r, q=v['q_no_rope'][i],k=v['k_no_rope'][i],q_native=v['matcher_q'][i],k_native=v['matcher_k'][i],
                 owner_mass=v['writer'][i][0][0],rival_mass=v['writer'][i][1][0],owner_write=v['writer'][i][0][1],rival_write=v['writer'][i][1][1]) for i,r in enumerate(R)]
def paircode(r):return r['template'],r['order'],r['digit_order'],r['target_slot']
def main(a):
    model,tok=load(a.assets,a.threads,'bfloat16')
    r=rows_for(a,tok);obs=[]
    for i in range(0,len(r),a.batch):
        obs.extend(cap(model,r[i:i+a.batch],a.matcher,a.writer));print('cross',len(obs),'/',len(r),flush=True)
    by=defaultdict(dict)
    for x in obs:by[paircode(x)][x['lang']]=x
    diff=defaultdict(dict)
    for x in obs:diff[x['lang'],x['template'],x['digit_order'],x['drug']][x['order']]=x
    ml,mh=a.matcher;alpha=model.model.layers[ml].self_attn.scaling
    theta=(model.config.rope_theta if model.config.layer_types[ml]=='full_attention' else model.config.rope_local_base_freq)
    F=theta**(-torch.arange(0,256,2,dtype=torch.float32)/256)
    def rotate(x,lag):
        phase=lag*F;ph=torch.cat([phase,phase]);u,v=x.chunk(2)
        return x*ph.cos()+torch.cat([-v,u])*ph.sin()
    def dot(q,k,slot):return float((q@(k[slot]-k[1-slot]))*alpha)
    result=[]
    for (frame,order,dorder,slot),v in by.items():
        assert set(v)=={'en','bg'}
        lags=[sum(v[l]['digits'][i]-(len(v[l]['ids'])-1) for l in ['en','bg'])/2 for i in (0,1)]
        for ql in ['en','bg']:
            for kl in ['en','bg']:
                w=v[ql]; x=v[kl]
                n=dot(w['q_native'],x['k_native'],slot)
                n0=dot(w['q'],x['k'],slot)
                na=dot(w['q'],torch.stack([rotate(x['k'][i],lags[i]) for i in (0,1)]),slot)
                result.append(dict(frame=frame,order=order,digit_order=dorder,slot=slot,query_lang=ql,key_lang=kl,native_gap=n,zero_rope_gap=n0,common_lag_gap=na))
    measures=[]
    cos=torch.nn.functional.cosine_similarity
    for (frame,order,dorder,slot),v in by.items():
        a1,b1=v['en'],v['bg']
        row=dict(frame=frame,order=order,digit_order=dorder,slot=slot,
                 owner_cross_cos=float(cos(a1['owner_write'],b1['owner_write'],dim=0)),rival_cross_cos=float(cos(a1['rival_write'],b1['rival_write'],dim=0)))
        for k,r in v.items():
            donor=diff[k,frame,dorder,r['drug']][1-order]
            gap=r['owner_mass']-r['rival_mass']
            native=float(r['q_native']@r['k_native'][0])*alpha
            dn=float(r['q_native']@donor['k_native'][0])*alpha
            row[k+'_owner_mass']=r['owner_mass'];row[k+'_rival_mass']=r['rival_mass']
            row[k+'_attention_gap']=gap
            row[k+'_owner_first_key_signal']=(native-dn)*(1 if slot==0 else -1)
            row[k+'_owner_rival_cos']=float(cos(r['owner_write'],r['rival_write'],dim=0))
        measures.append(row)
    a.out.mkdir(parents=True,exist_ok=True)
    write(a.out/'cross_qk.csv',result);write(a.out/'owner_gap_and_write.csv',measures)
    b=defaultdict(list)
    for r in result:b[r['query_lang']+r['key_lang']].append(r)
    sn={k:{m:float(np.mean([r[m] for r in rr])) for m in ['native_gap','zero_rope_gap','common_lag_gap']} for k,rr in b.items()}
    co={}
    for l in ('en','bg'):
        ii=[r for r in measures if r['slot']==0]
        co[l]={'mean_owner_gap':float(np.mean([r[l+'_attention_gap'] for r in ii])),
               'mean_name_swap_key_signal':float(np.mean([r[l+'_owner_first_key_signal'] for r in ii])),
               'pearson':float(np.corrcoef([r[l+'_attention_gap'] for r in ii],[r[l+'_owner_first_key_signal'] for r in ii])[0,1]),
               'n_cases':len(ii)}
    (a.out/'summary.json').write_text(json.dumps({'matcher':a.matcher,'writer':a.writer,'qk':sn,'owner_gap':co,'owner_cross_lang_cos_mean':float(np.mean([r['owner_cross_cos'] for r in measures]))},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,default=Path('scale-binding/assets'));p.add_argument('--inputs',type=Path,default=Path('scale-binding/data/inputs.json'));p.add_argument('--archive',type=Path,default=Path('scale-binding/data/reference/factorial_inputs.json'))
    p.add_argument('--original',type=Path,default=Path('binding-shortcuts/data/inputs.json'));p.add_argument('--out',type=Path,required=True);p.add_argument('--matcher',type=lh,required=True);p.add_argument('--writer',type=lh,required=True)
    p.add_argument('--all-variants',action='store_true');p.add_argument('--threads',type=int,default=3);p.add_argument('--batch',type=int,default=16);p.add_argument('--cohort',default='original');main(p.parse_args())
