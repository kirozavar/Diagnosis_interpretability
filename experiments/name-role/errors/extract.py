"""Measure case features for original C clause, second-duration queries only."""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scale-binding/mech/roles'))
from read import load, load_rows, write
from keys import captures
from cross import cap

MATCHER, WRITER = (17,2), (16,3)


def main(a):
    s=a.scale
    base=(s/'behavior/gate/per_prompt.csv').open()
    gate={r['id']:r for r in csv.DictReader(base) if
        (r['cohort'],r['condition'],r['family'],r['shot'],r['target_slot'])==('original','C','clause','0','1')}
    assert len(gate)==32
    assert {l:sum(x['exact']=='True' for x in gate.values() if x['lang']==l) for l in ['en','bg']}=={'en':10,'bg':10}
    prior={r['id']:r for r in csv.DictReader((s/'mech/roles/keypath/summary_per_prompt.csv').open())}
    prior_patch={r['id']:r for r in csv.DictReader((s/'mech/roles/keypath/writer_exact_holdout.csv').open()) if (r['layer'],r['head'])==('16','3')}
    readout={r['id']:r for r in csv.DictReader((s/'mech/roles/readout/per_prompt.csv').open()) if (r['layer'],r['head'])==('17','2') and r['id'] in gate}
    model,tok=load(s/'assets',a.threads,'bfloat16')
    for p in model.parameters():p.requires_grad_(False)
    orig=s.parent/'binding-shortcuts/data/inputs.json'
    R=load_rows(s/'data/inputs.json',tok,s/'data/reference/factorial_inputs.json',orig,{('original',l,0,'C','clause') for l in ['en','bg']},4)
    d={(v['lang'],v['template'],v['order'],v['digit_order'],v['drug']):v for v in R}
    selected=[v for v in R if v['id'] in gate]
    assert set(r['id'] for r in selected)==set(gate)
    rows=[]
    scale=model.model.layers[17].self_attn.scaling
    cos=torch.nn.functional.cosine_similarity
    for i in range(0,len(selected),a.batch):
        rr=selected[i:i+a.batch]
        dd=[d[r['lang'],r['template'],1-r['order'],r['digit_order'],r['drug']] for r in rr]
        assert all(r['target_slot']==1 and z['target_slot']==0 and len(r['ids'])==len(z['ids']) and r['digits']==z['digits'] for r,z in zip(rr,dd))
        q0,k0,z0=captures(model,rr,MATCHER)
        _,k1,z1=captures(model,dd,MATCHER)
        q2,k2,_=captures(model,rr,MATCHER,patch=(*WRITER,z1[16][0][:,:,3]))
        qn,kn,_=captures(model,rr,MATCHER,patch=(*WRITER,z0[16][0][:,:,3]))
        assert torch.equal(q0,qn) and torch.equal(k0,kn), 'clean no-op failed'
        observed={}
        def tap_final(_m,_inp,out):
            observed['answer']=out.last_hidden_state[:,-1].detach().float()
        ht=model.model.register_forward_hook(tap_final)
        try:
            cr=cap(model,rr,MATCHER,WRITER)
        finally:
            ht.remove()
        idpairs=torch.as_tensor([[r['ids'][r['digits'][i]] for i in (0,1)] for r in rr])
        answer_digit=(observed['answer'][:,None,:]*model.lm_head.weight[idpairs].detach().float()).sum(-1)

        S=lambda k:(q0[:,None,:]*k).sum(-1)*scale
        v0,v1,v2=map(S,(k0,k1,k2))
        for j,r in enumerate(rr):
            rid=r['id']; g=gate[rid]; prior_row=prior.get(rid); ppatch=prior_patch.get(rid)
            native=float(v0[j,1]-v0[j,0]); sw=float(v1[j,1]-v1[j,0]); patched=float(v2[j,1]-v2[j,0])
            native_deviation=native-float(readout[rid]['qk_target_minus_rival']) if rid in readout else None
            swap_deviation=(native-sw)-float(prior_row['digit_key_shift']) if prior_row else None
            h3_deviation=(native-patched)-float(ppatch['causal_shift']) if ppatch else None
            ac=cr[j]; own=ac['owner_write']; riv=ac['rival_write']
            rows.append(dict(id=rid,note_id=r['note_id'], lang=r['lang'],frame=r['template'],digit_order=r['digit_order'],name_order=r['order'],
                  drug=r['drug'],target_slot=1,native_deviation=native_deviation,swap_deviation=swap_deviation,h3_deviation=h3_deviation,expected=g['expected'],raw_output=g['raw_output'],correct=int(g['exact']=='True'),
                  fixed_q_h3_shift=native-patched,native_key_margin=native,name_swap_key_shift=native-sw,
                  first_key_h3_shift=float(v0[j,0]-v2[j,0]),second_key_h3_shift=float(v0[j,1]-v2[j,1]),
                  owner_mass=ac['owner_mass'],rival_mass=ac['rival_mass'],owner_minus_rival_mass=ac['owner_mass']-ac['rival_mass'],
                  owner_write_norm=float(own.norm()),rival_write_norm=float(riv.norm()),owner_rival_write_cos=float(cos(own,riv,dim=0)),
                  restricted_digit_margin=float(answer_digit[j,1]-answer_digit[j,0]),
                  archived_restricted_digit_margin=readout[rid]['conditional_margin'] if rid in readout else '',
                  archived_name_swap_shift=prior_row['digit_key_shift'] if prior_row else '',
                  archived_h3_shift=ppatch['causal_shift'] if ppatch else ''))
        print(i+len(rr),'/',len(selected),flush=True)
    a.out.mkdir(parents=True,exist_ok=True)
    write(a.out/'case_features.csv',rows)
    (a.out/'audit.json').write_text(json.dumps({'pinned_gate_correct':{'en':10,'bg':10},'slot':1,'n':len(rows),
         'path':'Fixed clean L17H2 answer Q, replace only L16H3 outputs (pre-W_O) at two digits with same requested drug spelling and opposite note drug order; recompute digit keys; score actual relative rotations.',
         'exact_noop':True,'archive_recheck_max_abs':{x:max(abs(r[x]) for r in rows if r[x] is not None) for x in ('native_deviation','swap_deviation','h3_deviation')}},indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scale',type=Path,default=Path('scale-binding'))
    p.add_argument('--out',type=Path,default=Path('name-role/errors/results'))
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--batch',type=int,default=8)
    main(p.parse_args())
