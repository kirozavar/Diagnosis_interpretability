"""Directed same-note opposite-query edge attribution patching (EAP)."""
import argparse,csv,gc,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch_replay import Model

ROLES=("all_positions","query_name","post_query","answer_label","answer_colon","answer_space")


def writer_name(key):
    l,k,h=key
    return "embed" if k=="embed" else f"L{l}H{h}" if k=="head" else f"L{l}MLP"


def write(path,rows):
    cols=list(dict.fromkeys(k for r in rows for k in r))
    if not cols:return
    with path.open("w",encoding="utf-8",newline="") as f:
        q=csv.DictWriter(f,fieldnames=cols);q.writeheader();q.writerows(rows)


def records(path,variants,all_conditions):
    a=json.loads(path.read_text())
    grouped=defaultdict(list)
    conditions=("A","B","C","D") if all_conditions else ("A","C")
    for x in a:
        if x["condition"] in conditions:
            grouped[x["note_id"]].append(x)
    result=[]
    for _,pair in sorted(grouped.items()):
        r,s=sorted(pair,key=lambda v:v["target_slot"])
        assert r["target_slot"]==0 and s["target_slot"]==1
        assert len(r["ids"])==len(s["ids"]) and r["key_positions"]==s["key_positions"]
        assert r["digit_ids"]==s["digit_ids"] and r["query_positions"]==s["query_positions"]
        qp=r["query_positions"]
        different=[i for i,(u,v) in enumerate(zip(r["ids"],s["ids"])) if u!=v]
        assert different and set(different)<=set(qp) and min(different)>max(r["key_positions"])
        t=int(r["template"])
        assignment=(int(r["order"]),int(r["digit_order"]))
        preferred=[(t%2,(t//2)%2),((t+1)%2,(t//2)%2),(t%2,(1+t//2)%2),((t+1)%2,(1+t//2)%2)]
        if assignment not in preferred[:variants]:continue
        for a,b in ((r,s),(s,r)):
            result.append((preferred.index(assignment),a,b,min(different)))
    result.sort(key=lambda t:(t[0],t[1]["note_id"],t[1]["target_slot"]))
    return [t[1:] for t in result]


def pack(rr,who=0):
    t=max(len(p[who]["ids"]) for p in rr);n=len(rr)
    ids=torch.zeros((n,t),dtype=torch.int64);mask=torch.zeros((n,t),dtype=torch.bool)
    choice=[]
    for j,(r,s,_) in enumerate(rr):
        x=(r,s)[who]["ids"]
        ids[j,:len(x)]=torch.tensor(x);mask[j,:len(x)]=True
        a=r["target_slot"]
        choice.append([r["digit_ids"][a],r["digit_ids"][1-a]])
    return ids,mask,torch.tensor(choice)


def position(r,p):
    e=len(r["ids"])-1
    if p==e:return "answer_space"
    if p==e-1:return "answer_colon"
    if p in r["query_positions"]:return "query_name"
    if r["ids"][p] in (107,108):return "post_query"
    return "answer_label"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ("weights","config","records","reference","out"):
        parser.add_argument("--"+n,type=Path,required=True)
    parser.add_argument("--batch",type=int,default=4)
    parser.add_argument("--threads",type=int,default=6)
    parser.add_argument("--variants",type=int,choices=(1,2,3,4),default=1)
    parser.add_argument("--include-bd",action="store_true")
    parser.add_argument("--smoke",action="store_true")
    arg=parser.parse_args()
    torch.set_num_threads(arg.threads)
    torch.set_num_interop_threads(1)
    cfg=json.loads(arg.config.read_text())
    rr=records(arg.records,arg.variants,arg.include_bd)
    if arg.smoke:
        rr=[v for v in rr if v[0]["template"]==0]
    with arg.reference.open(newline="") as f:ref={r["id"]:float(r["forced_margin"]) for r in csv.DictReader(f)}
    model=Model(arg.weights,cfg)
    senders=[(-1,"embed",0)]+[(l,"head",h) for l in range(model.n) for h in range(model.h)]+[(l,"mlp",0) for l in range(model.n)]
    receiver=[(l,k,h) for l in range(model.n) for k in ("q","k","v") for h in range(model.h)]+[(l,"mlp",0) for l in range(model.n)]+[(model.n,"final",0)]
    timeline=np.array([[int(sl<rl or (sl==rl and st=="head" and rt=="mlp"))
                       for rl,rt,rh in receiver] for sl,st,sh in senders],dtype=bool)
    def rname(r):
        l,k,h=r
        return f"L{l}H{h}.{k}" if k in ("q","k","v") else ("final" if k=="final" else f"L{l}.{k}")
    groups=sorted({(r["condition"],r["lang"],int(r["template"])) for r,s,_ in rr})
    gidx={g:i for i,g in enumerate(groups)}
    shape=(len(groups),len(ROLES),len(senders),len(receiver))
    esum=np.zeros(shape,np.float64);eabs=np.zeros(shape,np.float64)
    nn=np.zeros((len(groups),len(ROLES)),np.int64)
    heads=[];run=[];node=[];zero_rows=[]
    worst={"clean_reference_margin_abs_error":0.0,"corrupt_reference_margin_abs_error":0.0,
           "upstream_pre_query_writer_max_abs_delta":0.0,"upstream_pre_query_head_max_abs_delta":0.0}
    arg.out.mkdir(parents=True,exist_ok=True)
    def persist(out,n_done):
        out.mkdir(parents=True,exist_ok=True)
        write(out/"head_scores.csv",heads)
        write(out/"margin_reference.csv",run)
        write(out/"prefix_zero.csv",zero_rows)
        np.savez_compressed(out/"edge_scores_by_frame.npz",condition=[g[0] for g in groups],lang=[g[1] for g in groups],
                            template=[g[2] for g in groups],roles=ROLES,sender=[writer_name(k) for k in senders],
                            receiver=[rname(k) for k in receiver],valid_edge=timeline,signed_sum=esum.astype(np.float32),
                            absolute_sum=eabs.astype(np.float32),n_arms=nn)
        (out/"notes.json").write_text(json.dumps([r for r,s,_ in rr[:n_done]],ensure_ascii=False,indent=2)+"\n")
        meta=dict(n_directions=n_done,n_notes=n_done//2,n_group_frames=len(groups),roles=ROLES,
                  n_senders=len(senders),n_receivers=len(receiver),n_legal_same_position_edges=int(timeline.sum()),
                  audit=worst,
                  explanation="Gradient at opposite-query corrupted endpoint; direction is clean minus corrupt sender write, objective fixed to clean requested digit minus rival. Each A/C bilingual frame contributes a counterbalanced paired note. GQA receiver paths have shared K/V weights but gradients separated after head use by explicit equal copies. Writer vectors are native whole-branch-RMS normalized head projections; edge scoring does not make these edge labels literal independently existing wires. Before earliest changed query token, the causal prefix cannot contain any sender differences. A zero attribution there is not evidence that the note-token route is unnecessary.")
        (out/"audit.json").write_text(json.dumps(meta,indent=2)+"\n")
    for start in range(0,len(rr),arg.batch):
        group=rr[start:start+arg.batch]
        with torch.no_grad():
            clean=model.forward(*pack(group,0),capture=True)
        corrupt=model.forward(*pack(group,1),capture=True,track=True)
        cm=clean["logits"][:,0]-clean["logits"][:,1]
        xm=corrupt["logits"][:,0]-corrupt["logits"][:,1]
        xm.sum().backward()
        for i,(r,s,p0) in enumerate(group):
            a=float(cm[i]);b=float(xm[i].detach())
            ac=abs(a-ref[r["id"]]);bc=abs(b+ref[s["id"]])
            worst["clean_reference_margin_abs_error"]=max(worst["clean_reference_margin_abs_error"],ac)
            worst["corrupt_reference_margin_abs_error"]=max(worst["corrupt_reference_margin_abs_error"],bc)
            if max(ac,bc)>=2e-4:
                raise RuntimeError(f"FP32 replay mismatch {r['id']} / {s['id']}: {ac:.5g}, {bc:.5g}")
            meta=dict(id=r["id"],donor_id=s["id"],note_id=r["note_id"],condition=r["condition"],lang=r["lang"],
                      template=int(r["template"]),clean_target_slot=r["target_slot"],order=r["order"],digit_order=r["digit_order"])
            run.append({**meta,"first_differing_query_position":p0,"answer_position":len(r["ids"])-1,
                        "clean_margin":a,"corrupt_margin_under_clean_objective":b,"margin_to_restore":a-b,
                        "clean_reference_error":ac,"corrupt_reference_error":bc})
            e=len(r["ids"])-1
            keep=range(p0,e+1)
            sw=[];rg=[]
            for key in senders:
                before=clean["writers"][key][i,:e+1]-corrupt["writers"][key][i,:e+1]
                err=float(before[:p0].abs().max())
                worst["upstream_pre_query_writer_max_abs_delta"]=max(worst["upstream_pre_query_writer_max_abs_delta"],err)
                sw.append(before[p0:])
            for l,k,h in receiver:
                raw=corrupt["receivers"][k,l].grad
                rg.append(raw[i,h,p0:e+1] if k in ("q","k","v") else raw[i,p0:e+1])
            # All legal edges between residual senders and receiver-input paths
            # occur at the same token; attention's cross-token mixing is internal
            # to the differentiated Q/K/V receiver.
            delta=torch.stack(sw,dim=1)
            grad=torch.stack(rg,dim=1)
            edges=torch.bmm(delta,grad.transpose(1,2)).detach().numpy()
            edges*=timeline
            gi=gidx[r["condition"],r["lang"],r["template"]]
            byrole={k:[] for k in ROLES}
            byrole["all_positions"]=list(range(len(keep)))
            for l in range(model.n):
                raw=clean["heads"][l][i,:,:e+1]-corrupt["heads"][l][i,:,:e+1]
                err=float(raw[:,:p0].abs().max())
                worst["upstream_pre_query_head_max_abs_delta"]=max(worst["upstream_pre_query_head_max_abs_delta"],err)
                g=corrupt["head_nodes"][l].grad[i]
                scores=(raw[:,p0:] * g[:,p0:e+1]).sum(-1).detach().numpy()
                for j,p in enumerate(keep):
                    rol=position(r,p)
                    for h in range(model.h):
                        score=float(scores[h,j])
                        heads.append({**meta,"layer":l,"head":h,"position":p,"answer_offset":p-e,
                                      "position_role":rol,"signed_score":score,"abs_score":abs(score)})
            for j,p in enumerate(keep):
                rol=position(r,p)
                byrole[rol].append(j)
                if p in r["query_positions"]:
                    assert rol=="query_name"
            for j,rol in enumerate(ROLES):
                posns=byrole[rol]
                if not posns:continue
                q=edges[posns].astype(np.float64).sum(axis=0)
                esum[gi,j]+=q;eabs[gi,j]+=np.abs(q);nn[gi,j]+=1
            # Explicit audit of GQA path gates and exact zero source deltas
            # rather than interpreting architectural invisibility as irrelevance.
            zero_rows.append({**meta,"n_unchanged_prefix_positions":p0,
                              "n_measured_nonprefix_positions":e-p0+1})
        print("EAP",start+len(group),"/",len(rr),"reference max",
              max(worst["clean_reference_margin_abs_error"],worst["corrupt_reference_margin_abs_error"]),flush=True)
        del clean,corrupt,cm,xm,delta,grad,edges
        gc.collect()
        if arg.variants>1 and start+len(group)==len(rr)//arg.variants:
            persist(arg.out/"first_variant",start+len(group))
            print("Balanced first-variant snapshot complete",flush=True)
    if max(worst["upstream_pre_query_writer_max_abs_delta"],worst["upstream_pre_query_head_max_abs_delta"])>2e-4:
        raise RuntimeError(f"Unexpected pre-query directional influence {worst}")
    persist(arg.out,len(rr))


if __name__=="__main__":
    main()
