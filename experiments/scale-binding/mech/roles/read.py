"""Role readout: same-note query swaps and every head's native QK choices."""
import argparse,csv,json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from transformers.models.gemma3 import modeling_gemma3 as gm
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'behavior'))
from run_gate import load,ids_for,write
class Hook:
    """Tap rotated Q/K and V without replacing native SDPA results."""
    def __init__(self):
        self.prev=gm.ALL_ATTENTION_FUNCTIONS['sdpa'];self.fn=None
    def __enter__(self):
        def new(module,q,k,v,mask,**kw):
            if self.fn is not None:self.fn(module,q,k,v,mask,kw)
            return self.prev(module,q,k,v,mask,**kw)
        gm.ALL_ATTENTION_FUNCTIONS.register('sdpa',new)
        return self
    def __exit__(self,typ,val,tb):gm.ALL_ATTENTION_FUNCTIONS.register('sdpa',self.prev)

def load_rows(p,tok,archive,original,eligible,variants):
    meta={}
    for c,s in [('factorial',archive),('original',original)]:
        for x in json.loads(s.read_text()):meta[c,x['id']]=x
    x=json.loads(p.read_text());out=[]
    for r in x:
        k=(r['cohort'],r['lang'],r['shot'],r['condition'],r['family'] if r['condition']=='C' else 'all')
        if k not in eligible or r.get('order') is None or 'amounts' not in r:continue
        if variants==1 and (r['order'],r['digit_order'])!=(r['template']%2,(r['template']//2)%2):continue
        a=meta[r['cohort'],r['source_id']]
        ids=ids_for(tok,r['prompt']+' ');offset=len(ids)-len(a['ids'])
        assert ids[-1]==tok.token_to_id('▁') and offset>=0
        # The duration/query tail is an exact token sequence translated by the demo prefix.
        assert ids[-(len(a['ids'])-int(min(a['key_positions']))+3):]==a['ids'][-(len(a['ids'])-int(min(a['key_positions']))+3):]
        assert all(ids[i+offset]==tok.token_to_id(str(d)) for i,d in zip(a['key_positions'],r['amounts']))
        out.append(dict(r,ids=ids,digits=[q+offset for q in a['key_positions']],qname=[q+offset for q in a['query_positions']],
                        names=[[q+offset for q in a['source_token_positions'][j]] for j in (0,1)],mentions=[dict(m,positions=[q+offset for q in m['positions']]) for m in a['mentions']]))
    return out

def pack(r):
    n=max(len(x['ids']) for x in r);b=len(r)
    pts=torch.zeros((b,n),dtype=torch.long);mask=torch.zeros_like(pts)
    for i,x in enumerate(r):
        pts[i,-len(x['ids']):]=torch.tensor(x['ids'])
        mask[i,-len(x['ids']):]=1
    pos=mask.cumsum(-1)-1
    return pts,mask,pos.clamp(min=0),n-np.array([len(x['ids']) for x in r])

def main(a):
    model,tok=load(a.assets,a.threads,'bfloat16')
    source=list(csv.DictReader(open(a.gate)))
    eligible=set()
    for r in source:
        if r['shot']!=str(a.shot) or r['above_reference']!='True':continue
        if r['condition']=='C' and r['family']=='all':continue
        eligible.add((r['cohort'],r['lang'],int(r['shot']),r['condition'],r['family']))
    R=load_rows(a.inputs,tok,a.archive,a.original,eligible,a.variants)
    nd=defaultdict(list)
    for r in R:nd[r['note_id']].append(r)
    for z in nd.values():
        z.sort(key=lambda r:r['target_slot'])
        assert len(z)==2 and len(z[0]['ids'])==len(z[1]['ids'])
        assert all(i in z[0]['qname'] for i,(u,v) in enumerate(zip(z[0]['ids'],z[1]['ids'])) if u!=v)
    R=[r for k in sorted(nd) for r in nd[k]]
    a.out.mkdir(parents=True,exist_ok=True)
    by=[];rank=[]
    with torch.inference_mode(),Hook() as h:
        for i in range(0,len(R),a.batch):
            rr=R[i:i+a.batch];ids,mask,pos,off=pack(rr)
            b=len(rr);ii=np.arange(b);sizes=model.config.num_attention_heads
            kd=torch.as_tensor(np.array([r['digits'] for r in rr])+off[:,None])
            ss=np.array([r['target_slot'] for r in rr],int)
            tt=torch.as_tensor(np.array([[tok.token_to_id(str(d)) for d in r['amounts']] for r in rr]))
            pair=np.arange(b)^1
            base=[]
            def trace(m,q,k,v,_mask,kw):
                att=m.scaling
                qr=q[:,:,-1].float()
                ks=k[:,0].float()
                vv=v[:,0].float()
                kpair=ks[ii[:,None],kd]
                vpair=vv[ii[:,None],kd]
                torch.testing.assert_close(kpair,kpair[pair],rtol=0,atol=0)
                torch.testing.assert_close(vpair,vpair[pair],rtol=0,atol=0)
                score=torch.einsum('bhd,btd->bht',qr,ks)*att
                score.masked_fill_(~mask[:,None,:].bool(),-torch.inf)
                pp=score.softmax(-1)
                pa=pp[ii[:,None],np.arange(sizes)[None],kd[ii,ss,None]]
                pb=pp[ii[:,None],np.arange(sizes)[None],kd[ii,1-ss,None]]
                sa=score[ii[:,None],np.arange(sizes)[None],kd[ii,ss,None]]
                sb=score[ii[:,None],np.arange(sizes)[None],kd[ii,1-ss,None]]
                qs=[]
                for j,r in enumerate(rr):qs.append(pp[j,:,np.array(r['qname'])+off[j]].sum(-1))
                qq=torch.stack(qs)
                for j,r in enumerate(rr):
                    for k0 in range(sizes):
                        base.append((r,k0,m.layer_idx,float(pa[j,k0]),float(pb[j,k0]),float(sa[j,k0]-sb[j,k0]),float(qq[j,k0])))
            h.fn=trace
            result=model.model(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False)
            last=result.last_hidden_state[:,-1].float()
            w=model.lm_head.weight[tt].float(); m=(last[:,None]*w).sum(-1)
            marg={(r['id']):float(m[j,ss[j]]-m[j,1-ss[j]]) for j,r in enumerate(rr)}
            for r,k0,l,pa,pb,kmg,qm in base:
                by.append(dict(id=r['id'],note_id=r['note_id'],lang=r['lang'],cohort=r['cohort'],condition=r['condition'],family=r['family'],frame=r['template'],target_slot=r['target_slot'],layer=l,head=k0,
                               target_mass=pa,rival_mass=pb,qk_target_minus_rival=kmg,query_name_mass=qm,conditional_margin=marg[r['id']]))
            print('read',i+len(rr),'/',len(R),flush=True)
    write(a.out/'per_prompt.csv',by)
    d=defaultdict(list)
    for r in by:d[r['cohort'],r['lang'],r['condition'],r['family'],r['layer'],r['head']].append(r)
    for (co,l,c,f,ly,h),z in sorted(d.items()):
        q=defaultdict(list)
        for t in z:q[t['note_id']].append(t)
        rank.append(dict(cohort=co,lang=l,condition=c,family=f,layer=ly,head=h,n_notes=len(q),
                         mean_digit_mass=float(np.mean([r['target_mass']+r['rival_mass'] for r in z])),
                         mean_target_gap=float(np.mean([r['target_mass']-r['rival_mass'] for r in z])),
                         query_name_mass=float(np.mean([r['query_name_mass'] for r in z])),
                         qk_query_switch=float(np.mean([sum(r['qk_target_minus_rival'] for r in rr) for rr in q.values()])),
                         both_correct_digit_rank=sum(all(r['qk_target_minus_rival']>0 for r in rr) for rr in q.values())))
    write(a.out/'read_summary.csv',rank)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,default=Path('scale-binding/assets'));p.add_argument('--inputs',type=Path,default=Path('scale-binding/data/inputs.json'));p.add_argument('--archive',type=Path,default=Path('scale-binding/data/reference/factorial_inputs.json'))
    p.add_argument('--original',type=Path,default=Path('binding-shortcuts/data/inputs.json'));p.add_argument('--gate',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,default=3);p.add_argument('--batch',type=int,default=16);p.add_argument('--shot',type=int,default=0);p.add_argument('--variants',choices=(1,4),type=int,default=1);main(p.parse_args())
