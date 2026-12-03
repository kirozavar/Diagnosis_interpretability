"""Decompose query-swap effects at shortlisted cue heads into per-source-token weights and values."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer
from run import Runner,inputs,batches,load_batch,write

def role_assign(row,other,tok):
    p=row['prompt']; note=row['note']; start=p.rfind(note); end=start+len(note)
    enc=tok.encode(p,add_special_tokens=False)
    mapping=[]
    def find(s):
        ind=note.casefold().find(str(s).casefold())
        if ind<0: raise ValueError(f"{s} missing in {note}")
        return (start+ind,start+ind+len(str(s)))
    targets={k:find(s) for k,s in [('target_digit',row['amount']),('rival_digit',other['amount']),('target_name',row['drug']),('rival_name',other['drug'])]}
    for i,(l,r) in enumerate(enc.offsets):
        inp_i=i+int(enc.ids[0]!=2)
        role=next((k for k,(a,b) in targets.items() if l<b and r>a),None)
        if role is None: role='other_note' if l<end and r>start else row['roles'][inp_i]
        mapping.append(role)
    if enc.ids[0]!=2:mapping=['prefix']+mapping
    return mapping+['answer_space']

def main(a):
    assert a.gate_done.is_file()
    torch.set_num_threads(a.threads); torch.set_num_interop_threads(1)
    tok=Tokenizer.from_file(str(a.assets/'tokenizer.json'))
    rows,_=inputs(a.inputs,tok,{tuple(i.split(':')) for i in a.allow})
    partner={(r['group'],r['note_id'],r['target_slot']):r for r in rows}
    rows=[dict(r,source_roles=role_assign(r,partner[r['group'],r['note_id'],1-r['target_slot']],tok)) for r in rows if r['holdout']]
    shortlist=defaultdict(list)
    for r in csv.DictReader(a.ranks.open()):
        if r['role']=='answer_space' and int(r['rank_signed'])<=a.top:
            shortlist[r['group']].append((int(r['layer']),int(r['head'])))
    rr=Runner(a)
    report=[]; biggest=0.; recon=0.; product=0.
    for bb in batches(rows,a.batch):
        lhh=shortlist[bb[0]['group']]
        clean,corr,mask,tg,rv=load_batch(bb)
        def native(ids,grad):
            values={}; weights={}; handles=[]
            for l in set(l for l,h in lhh):
                def v(m,i,o,l=l): values[l]=o.detach().float()
                def att(m,i,o,l=l): weights[l]=o[1][:,:,-1].detach().float()
                sa=rr.layers[l].self_attn
                handles += [sa.v_proj.register_forward_hook(v),sa.register_forward_hook(att)]
            try:
                m,x=rr.run(ids,mask,tg,rv,grad=grad,capture=True)
                return m,x,values,weights
            finally:
                for h in handles:h.remove()
        rr.cfg._attn_implementation='sdpa'
        csd,_=rr.run(clean,mask,tg,rv)
        rsd,_=rr.run(corr,mask,tg,rv)
        rr.cfg._attn_implementation='eager'
        cm,c,cv,cw=native(clean,False)
        rm,r,rvv,rw=native(corr,True)
        biggest=max(biggest,float((cm-csd).abs().max()),float((rm-rsd).abs().max()))
        for l,h in lhh:
            # There is one shared native V lane in 1B Gemma.
            pc=cw[l][:,h,:,None]; pr=rw[l][:,h,:,None]
            vc=cv[l]; vr=rvv[l]
            start=h*rr.width; end=start+rr.width
            rc=c[l][:,-1,start:end].detach().float(); rp=r[l][:,-1,start:end].detach().float()
            g=r[l].grad[:,-1,start:end].float()
            recon=max(recon,float((rc-(pc*vc).sum(1)).abs().max()),float((rp-(pr*vr).sum(1)).abs().max()))
            w=(pc-pr)*(vc+vr)/2
            v=(vc-vr)*(pc+pr)/2
            product=max(product,float(((w+v)-(pc*vc-pr*vr)).abs().max()))
            shift=(w*g[:,None]).sum(-1); value=(v*g[:,None]).sum(-1)
            for i,b in enumerate(bb):
                off=clean.shape[1]-len(b['clean']); labels=np.array(b['source_roles']); assert len(labels)==len(b['clean'])
                for role in sorted(set(labels)):
                    idx=torch.tensor(np.flatnonzero(labels==role)+off)
                    report.append(dict(id=b['id'],note_id=b['note_id'],group=b['group'],template=b['template'],target_slot=b['target_slot'],
                       layer=l,head=h,source_role=role,num_tokens=len(idx),clean_mass=float(pc[i,idx].sum()),
                       switched_mass=float(pr[i,idx].sum()),weight_term=float(shift[i,idx].sum()),value_term=float(value[i,idx].sum())))
    keys=defaultdict(list)
    for r in report:keys[r['group'],r['layer'],r['head'],r['source_role']].append(r)
    a.out.mkdir(parents=True,exist_ok=True)
    write(a.out/'per_role.csv',report)
    write(a.out/'summary.csv',[dict(group=g,layer=l,head=h,source_role=k,n=len(v),**{c:float(np.mean([r[c] for r in v])) for c in ('clean_mass','switched_mass','weight_term','value_term')}) for (g,l,h,k),v in keys.items()])
    (a.out/'audit.json').write_text(json.dumps(dict(eager_vs_sdpa_candidate_margin_max=biggest,eager_mixture_max=recon,exact_symmetric_product_error_max=product,
       note='Descriptive actual attention and value decomposition projected through EAP gradient in eager backend; not ablation nor causal localization.'),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--assets',type=Path,default=Path('scale-binding/assets'))
    for k in ('inputs','out','ranks','gate-done'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--allow',action='append',required=True);p.add_argument('--top',type=int,default=2)
    p.add_argument('--threads',type=int,default=3);p.add_argument('--batch',type=int,default=4);main(p.parse_args())
