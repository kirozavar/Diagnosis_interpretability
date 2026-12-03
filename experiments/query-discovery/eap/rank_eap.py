"""Rank EAP separately by signed rescue and absolute influence, with frame splits."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np


def read(p):
    with p.open(newline="") as f:return list(csv.DictReader(f))


def write(p,rr):
    if not rr:return
    keys=list(dict.fromkeys(k for r in rr for k in r))
    with p.open("w",newline="",encoding="utf-8") as f:
        q=csv.DictWriter(f,fieldnames=keys);q.writeheader();q.writerows(rr)


def groups(rows):
    for r in rows:
        l=r["lang"];c=r["condition"]
        split="discovery" if int(r["template"])<4 else "holdout"
        for a,b in ((l,c),(l,"all"),("all",c),("all","all")):
            for d in (split,"all"):
                yield (a,b,d),r


def heads(path):
    per_arm=defaultdict(list)
    for r in read(path):
        value=float(r["signed_score"])
        h=int(r["layer"]),int(r["head"])
        for role in (r["position_role"],"all_positions",f"offset_{r['answer_offset']}"):
            k=r["id"],r["lang"],r["condition"],int(r["template"]),h[0],h[1],role
            per_arm[k].append(value)
    by=defaultdict(list);frame=defaultdict(list)
    rr=[dict(id=k[0],lang=k[1],condition=k[2],template=k[3],layer=k[4],head=k[5],role=k[6],
             signed=float(sum(v)),sum_abs_position=float(sum(map(abs,v)))) for k,v in per_arm.items()]
    for (a,b,d),r in groups(rr):
        key=(a,b,d,r["role"],r["layer"],r["head"])
        by[key].append(r)
    for r in rr:
        frame[r["lang"],r["condition"],r["template"],r["role"],r["layer"],r["head"]].append(r)
    def calc(base,x):
        z=np.array([r["signed"] for r in x]);y=np.array([r["sum_abs_position"] for r in x])
        return {**base,"n_arms":len(z),"signed_mean":float(z.mean()),"mean_abs_arm_role_sum":float(np.abs(z).mean()),
                "mean_sum_abs_position":float(y.mean()),"positive_arms":int((z>0).sum())}
    g=defaultdict(list)
    for (a,b,d,role,l,h),rr in by.items():
        g[a,b,d,role].append(calc(dict(lang=a,condition=b,split=d,role=role,layer=l,head=h),rr))
    rank=[]
    for k,v in sorted(g.items()):
        for metric,ranking,key in (("signed_mean","signed_rescue",lambda r:-r["signed_mean"]),
                                   ("mean_abs_arm_role_sum","absolute",lambda r:-r["mean_abs_arm_role_sum"]),
                                   ("signed_mean","signed_negative",lambda r:r["signed_mean"])):
            for i,r in enumerate(sorted(v,key=key),1):
                rank.append({**r,"ranking":ranking,"rank":i})
    frames=[]
    for (a,b,f,role,l,h),rr in sorted(frame.items()):
        frames.append(calc(dict(lang=a,condition=b,template=f,role=role,layer=l,head=h),rr))
    return rank,frames


def edges(path,limit):
    with np.load(path,allow_pickle=False) as a:
        cond=a["condition"];lang=a["lang"];tf=a["template"];roles=a["roles"].tolist()
        s=a["sender"];t=a["receiver"];valid=a["valid_edge"]
        sign=a["signed_sum"];ab=a["absolute_sum"];nn=a["n_arms"]
    out=[]
    valid_by={"all":valid,"internal":valid&(t[None,:]!="final")}
    for l in ("en","bg","all"):
        for c in (*sorted(set(cond.tolist())),"all"):
            incl=((lang==l) if l!="all" else np.ones(len(lang),bool)) & ((cond==c) if c!="all" else np.ones(len(cond),bool))
            for split in ("discovery","holdout","all"):
                ok=incl&((tf<4) if split=="discovery" else (tf>=4) if split=="holdout" else True)
                for j,rol in enumerate(roles):
                    n=int(nn[ok,j].sum())
                    if not n:continue
                    a=sign[ok,j].sum(axis=0)/n;b=ab[ok,j].sum(axis=0)/n
                    for typ,m in valid_by.items():
                        sci,rci=np.where(m)
                        ss=a[sci,rci];bb=b[sci,rci]
                        for ranking,key in (("signed_rescue",-ss),("absolute",-bb),("signed_negative",ss)):
                            order=np.argsort(key,kind="stable")[:limit]
                            for rank,i in enumerate(order,1):
                                out.append(dict(lang=l,condition=c,split=split,role=rol,filter=typ,ranking=ranking,rank=rank,
                                                sender=str(s[sci[i]]),receiver=str(t[rci[i]]),n_arms=n,
                                                signed_mean=float(ss[i]),mean_abs_arm_role_sum=float(bb[i])))
    return out


def report(out,head,edge,ref,audit):
    lines=["# Same-note query-swap EAP","",
           f"{audit['n_notes']} A/C notes in English and Bulgarian; {audit['n_directions']} reciprocal directions. "
           f"Independent frame split: templates 0–3 discovery; 4–7 holdout. The Torch FP32 margins match archived ONNX; "
           f"maximum clean/corrupt margin errors are {audit['audit']['clean_reference_margin_abs_error']:.3g} and "
           f"{audit['audit']['corrupt_reference_margin_abs_error']:.3g}.",
           "", "The score is gradient at the opposite-query endpoint times clean-minus-corrupt activation. Positive predicts recovery of the original requested digit’s target-minus-rival margin. "
           "Absolute ranking uses mean absolute within-arm, within-role attributed score; signed ordering does not hide opposing effects.",
           "", "## Finite baseline contrast", "",
           "| Language | Condition | Directions | Clean mean margin | Corrupt mean (clean target sign) | True change to restore |",
           "|---|---|---:|---:|---:|---:|"]
    for l in ("en","bg"):
        for c in sorted({r["condition"] for r in ref}):
            rr=[r for r in ref if (r["lang"],r["condition"])==(l,c)]
            if rr:
                m=[np.mean([float(r[k]) for r in rr]) for k in ("clean_margin","corrupt_margin_under_clean_objective","margin_to_restore")]
                lines.append(f"| {l} | {c} | {len(rr)} | {m[0]:+.3f} | {m[1]:+.3f} | {m[2]:+.3f} |")
    lines += ["", "## Top answer-space head outputs", "",
              "| Split | Rank by signed rescue | Head | Signed mean | Mean absolute |",
              "|---|---:|---|---:|---:|"]
    for split in ("discovery","holdout"):
        for r in head:
            if (r["lang"],r["condition"],r["split"],r["role"],r["ranking"])!=("all","all",split,"answer_space","signed_rescue") or r["rank"]>6:continue
            lines.append(f"| {split} | {r['rank']} | L{r['layer']}H{r['head']} | {r['signed_mean']:+.3f} | {r['mean_abs_arm_role_sum']:.3f} |")
    lines += ["", "## Top answer-space internal edges", "",
              "| Split | Rank by signed rescue | Sender → receiver | Signed mean | Mean absolute |",
              "|---|---:|---|---:|---:|"]
    for split in ("discovery","holdout"):
        for r in edge:
            if (r["lang"],r["condition"],r["split"],r["role"],r["ranking"],r["filter"])!=("all","all",split,"answer_space","signed_rescue","internal") or r["rank"]>6:continue
            lines.append(f"| {split} | {r['rank']} | {r['sender']} → {r['receiver']} | {r['signed_mean']:+.3f} | {r['mean_abs_arm_role_sum']:.3f} |")
    lines += ["", "See head_ranks.csv and edge_ranks.csv for signed negative and absolute rankings, per-group comparisons, and other aligned positions. The binary frame archive retains all tested legal edges rather than only the top ranks.",
              "", "## Structural scope",
              "", audit["explanation"],
              "", "All Q, K, and V receiver lanes are head-specific, including separate paths through shared GQA K/V weights. MLP inputs and final readout are separate receivers. A residual-stream edge is evaluated at one aligned token; cross-token attention is part of the receiver derivative. "
              "Attributions are local linear approximations; independent finite patches are needed to verify magnitude or sufficiency.",""]
    (out/"REPORT.md").write_text("\n".join(lines),encoding="utf-8")


def plot(out,rr):
    from matplotlib import use
    use("Agg")
    import matplotlib.pyplot as plt
    lookup={(r["split"],r["layer"],r["head"]):r for r in rr
            if (r["lang"],r["condition"],r["role"],r["ranking"])==("all","all","answer_space","signed_rescue")}
    if not all((s,l,h) in lookup for s in ("discovery","holdout") for l in range(18) for h in range(4)):
        return
    signed=np.array([[[lookup[s,l,h]["signed_mean"] for h in range(4)] for l in range(18)] for s in ("discovery","holdout")])
    absolute=np.array([[[lookup[s,l,h]["mean_abs_arm_role_sum"] for h in range(4)] for l in range(18)] for s in ("discovery","holdout")])
    fig,ax=plt.subplots(2,2,figsize=(10,8.7),layout="constrained")
    signed_limit=max(float(np.abs(signed).max()),1e-4)
    for j,s in enumerate(("Discovery frames 0–3","Held-out frames 4–7")):
        aa=ax[0,j];bb=ax[1,j]
        vs=aa.imshow(signed[j],aspect="auto",cmap="RdBu_r",vmin=-signed_limit,vmax=signed_limit)
        va=bb.imshow(absolute[j],aspect="auto",cmap="magma",vmin=0,vmax=absolute.max())
        aa.set_title(s+" · signed",weight="bold")
        bb.set_title(s+" · absolute",weight="bold")
        for a in (aa,bb):
            a.set_xticks(range(4));a.set_yticks(range(0,18,2));a.set_xlabel("Attention head");a.set_ylabel("Layer")
    fig.colorbar(vs,ax=ax[0,:],shrink=.82,label="Mean signed margin attribution")
    fig.colorbar(va,ax=ax[1,:],shrink=.82,label="Mean absolute within-arm attribution")
    fig.suptitle("Query-swap EAP at the answer token",weight="bold")
    fig.savefig(out/"answer_head_EAP.png",dpi=180,facecolor="white");plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--limit",type=int,default=30)
    a=p.parse_args()
    o=a.results
    hh,hf=heads(o/"head_scores.csv")
    ee=edges(o/"edge_scores_by_frame.npz",a.limit)
    write(o/"head_ranks.csv",hh);write(o/"head_scores_by_frame.csv",hf);write(o/"edge_ranks.csv",ee)
    report(o,hh,ee,read(o/"margin_reference.csv"),json.loads((o/"audit.json").read_text()))
    plot(o,hh)


if __name__=="__main__":
    main()
