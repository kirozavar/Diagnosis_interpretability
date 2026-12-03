"""Decompose node EAP by source token, separating attention and value changes."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

from query_eap import pack,records,write
from torch_replay import Model

TARGETS=((9,2),(10,3),(11,2),(12,1))


def role(r,p):
    e=len(r["ids"])-1
    s=r["target_slot"]
    if p==r["key_positions"][s]:return "target_digit"
    if p==r["key_positions"][1-s]:return "rival_digit"
    if p==r["unit_positions"][s]:return "target_unit"
    if p==r["unit_positions"][1-s]:return "rival_unit"
    for m in r["mentions"]:
        if p in m["positions"]:
            return "target_note_name" if m["owner_slot"]==s else "rival_note_name" if m["owner_slot"]==1-s else "unqueried_note_name"
    if p in r["query_positions"]:return "queried_name_token"
    if p==e:return "answer_self"
    if p==e-1:return "answer_colon"
    if p>max(r["query_positions"]):return "post_query_label_or_newline"
    if p>max(r["key_positions"]):return "after_digits_before_query_name"
    if p<min(pos for m in r["mentions"] for pos in m["positions"]):return "early_prefix"
    return "other_body"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("weights","config","records","reference","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--threads",type=int,default=3);p.add_argument("--batch",type=int,default=4)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    cfg=json.loads(a.config.read_text())
    model=Model(a.weights,cfg)
    rr=records(a.records,1,False)
    if a.smoke:rr=[r for r in rr if r[0]["template"]==0]
    with a.reference.open(newline="") as f:ref={r["id"]:float(r["forced_margin"]) for r in csv.DictReader(f)}
    wanted=[l for l,h in TARGETS]
    worst=dict(reference=0.,head_mixture=0.,symmetric_decomposition=0.,prefix_value_delta=0.)
    out=[]
    for i0 in range(0,len(rr),a.batch):
        group=rr[i0:i0+a.batch]
        with torch.no_grad():u=model.forward(*pack(group,0),source_layers=wanted)
        v=model.forward(*pack(group,1),track=True,track_receivers=False,source_layers=wanted)
        c=u["logits"][:,0]-u["logits"][:,1]
        d=v["logits"][:,0]-v["logits"][:,1]
        d.sum().backward()
        for i,(r,s,p0) in enumerate(group):
            e=len(r["ids"])-1
            worst["reference"]=max(worst["reference"],abs(float(c[i])-ref[r["id"]]),abs(float(d[i].detach())+ref[s["id"]]))
            for l,h in TARGETS:
                uc,uv=u["source"][l];vc,vv=v["source"][l]
                a1=uc[i,h,e,:e+1];b1=vc[i,h,e,:e+1]
                a2=uv[i,h,:e+1];b2=vv[i,h,:e+1]
                grad=v["head_nodes"][l].grad[i,h,e]
                direct=a1[:,None]*a2-b1[:,None]*b2
                attention=(a1-b1)[:,None]*(a2+b2)*.5
                values=(a1+b1)[:,None]*(a2-b2)*.5
                worst["symmetric_decomposition"]=max(worst["symmetric_decomposition"],
                    float((direct-attention-values).abs().max()))
                worst["head_mixture"]=max(worst["head_mixture"],
                    float((b1[:,None]*b2).sum(0).sub(v["head_nodes"][l][i,h,e].detach()).abs().max()))
                worst["prefix_value_delta"]=max(worst["prefix_value_delta"],float((a2[:p0]-b2[:p0]).abs().max()))
                det,att,val=[x@grad for x in (direct,attention,values)]
                for j,p in enumerate(r["ids"]):
                    out.append(dict(id=r["id"],note_id=r["note_id"],lang=r["lang"],condition=r["condition"],template=r["template"],
                                    clean_target_slot=r["target_slot"],layer=l,head=h,source_position=j,source_role=role(r,j),
                                    source_token=int(p),source_answer_offset=j-e,source_before_query=j<p0,
                                    clean_weight=float(a1[j]),corrupt_weight=float(b1[j]),
                                    score=float(det[j]),weight_component=float(att[j]),value_component=float(val[j])))
        print("Source transport",i0+len(group),"/",len(rr),flush=True)
    assert worst["reference"]<2e-4 and worst["head_mixture"]<1e-5 and worst["symmetric_decomposition"]<1e-5,worst
    a.out.mkdir(parents=True,exist_ok=True)
    write(a.out/"per_token.csv",out)
    notes=defaultdict(list)
    for r in out:notes[r["lang"],r["condition"],r["layer"],r["head"],r["source_role"],r["id"]].append(r)
    by=defaultdict(list)
    for (lang,cond,l,h,role0,ident),r in notes.items():
        for l0,c0 in ((lang,cond),(lang,"all"),("all",cond),("all","all")):
            by[l0,c0,l,h,role0].append([sum(t[k] for t in r) for k in ("score","weight_component","value_component")])
    summary=[]
    for (lang,cond,l,h,role0),vv in sorted(by.items()):
        z=np.array(vv)
        summary.append(dict(lang=lang,condition=cond,layer=l,head=h,source_role=role0,n_arms=len(z),signed_score=float(z[:,0].mean()),
                            mean_abs_score=float(np.abs(z[:,0]).mean()),weight_component=float(z[:,1].mean()),
                            value_component=float(z[:,2].mean())))
    write(a.out/"source_role_summary.csv",summary)
    payload=dict(n_arms=len(rr),audit=worst,
                 method="At the answer position, each exact delta to a head's native weighted-value mixture is decomposed by source token. Symmetric product rule: (p_clean-p_corrupt)*mean(V) + mean(p)*(V_clean-V_corrupt). Each summand is projected through the corrupted endpoint gradient at the same head output. This explains the local linearized write effect, not independent source-token causality.")
    (a.out/"audit.json").write_text(json.dumps(payload,indent=2)+"\n")


if __name__=="__main__":
    main()
