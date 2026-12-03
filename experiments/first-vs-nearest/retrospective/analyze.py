"""Retrospective attention/readout correlation, no new model inference."""
import argparse,csv,json
from math import comb
from pathlib import Path
import numpy as np


def read(p):
    with p.open() as f:return list(csv.DictReader(f))


def write(p,rows):
    with p.open("w",newline="",encoding="utf-8") as f:
        q=csv.DictWriter(f,fieldnames=list(rows[0]));q.writeheader();q.writerows(rows)


def corr(x,y):
    if min(np.std(x),np.std(y))<1e-12:return None
    return float(np.corrcoef(x,y)[0,1])


def rank(a):
    a=np.asarray(a)
    return np.array([np.sum(a<v)+(np.sum(a==v)+1)/2 for v in a])


def adjusted(rows, x, y, extra):
    cols=[np.ones(len(rows))]
    for k in ("frame",*extra):
        v=np.array([r[k] for r in rows])
        cols.extend(v==k for k in np.unique(v)[1:])
    X=np.column_stack(cols)
    reg=lambda z:z-X@np.linalg.lstsq(X,z,rcond=None)[0]
    return corr(reg(np.array([r[x] for r in rows])),reg(np.array([r[y] for r in rows])))


def metrics(rows, pairs, endpoint):
    x="gap";y=endpoint
    get=lambda data,k:np.array([r[k] for r in data])
    xv,yv=get(rows,x),get(rows,y)
    xp,yp=get(pairs,x),get(pairs,y)
    frames=sorted({r["frame"] for r in pairs})
    rng=np.random.default_rng(20261203)
    # Bootstrap entire four-note frame (two name-swap pairs); both amount orders stay together.
    fi=np.array([[i for i,r in enumerate(pairs) if r["frame"]==f] for f in frames])
    bootstrap=rng.integers(len(frames),size=(4999,len(frames)))
    j=fi[bootstrap].reshape(len(bootstrap),-1)
    u,v=xp[j],yp[j]
    u=u-u.mean(axis=1,keepdims=True);v=v-v.mean(axis=1,keepdims=True)
    bs=(u*v).sum(axis=1)/np.sqrt((u*u).sum(axis=1)*(v*v).sum(axis=1))
    lo=[corr(xp[[r["frame"]!=f for r in pairs]],yp[[r["frame"]!=f for r in pairs]]) for f in frames]
    alo=[adjusted([r for r in pairs if r["frame"]!=f],x,y,("digit_order",)) for f in frames]
    return dict(note_n=len(rows),swap_pair_n=len(pairs),frame_n=len(frames),
                note_pearson=corr(xv,yv),note_spearman=corr(rank(xv),rank(yv)),
                note_adjusted_frame_digit_and_owner=adjusted(rows,x,y,("digit_order","order")),
                pair_pearson=corr(xp,yp),pair_spearman=corr(rank(xp),rank(yp)),
                pair_adjusted_frame_and_digit=adjusted(pairs,x,y,("digit_order",)),
                pair_frame_bootstrap_95=np.quantile(bs[np.isfinite(bs)],[.025,.975]).tolist(),
                pair_leave_one_frame_out_range=[min(lo),max(lo)],
                pair_adjusted_leave_one_frame_out_range=[min(alo),max(alo)])


def pairmean(rows):
    index={r["note_id"]:r for r in rows}
    pairs=[]
    for r in rows:
        other=index[r["peer_note_id"]]
        assert other["peer_note_id"]==r["note_id"] and r["frame"]==other["frame"] and r["digit_order"]==other["digit_order"]
        if r["note_id"]>other["note_id"]:continue
        row=dict(pair_id=r["note_id"]+"|"+other["note_id"],lang=r["lang"],condition=r["condition"],frame=r["frame"],digit_order=r["digit_order"])
        for k in ("gap","first_key","both_keys","first_key_focal_query"):
            row[k]=(r[k]+other[k])/2
        pairs.append(row)
    assert len(pairs)*2==len(rows)
    return pairs


def chance(source):
    by={}
    for r in read(source/"04_greedy_accuracy.csv"):
        key=r["lang"],r["condition"],r["note_id"]
        by.setdefault(key,[]).append(r)
    groups={}
    for (lang,cond,_),rr in by.items():
        assert len(rr)==2 and {r["target_slot"] for r in rr}=={"0","1"}
        assert {int(r["expected"]) for r in rr}=={4,7}
        groups.setdefault((lang,cond),[]).append(all(r["exact_correct"]=="True" for r in rr))
    out=[]
    for (lang,cond),v in sorted(groups.items(),key=lambda z:(z[0][1],z[0][0])):
        n=len(v);k=sum(v);assert n==32
        mass=np.array([comb(n,i)*(.25**i)*(.75**(n-i)) for i in range(n+1)])
        out.append(dict(lang=lang,condition=cond,both_correct=k,notes=n,independent_uniform_expected=n/4,
                        fixed_first_both_correct=0,binom_below_inclusive=float(mass[:k+1].sum()),
                        binom_above_inclusive=float(mass[k:].sum()),
                        binom_exact_two_sided=float(mass[mass<=mass[k]+1e-15].sum())))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior",type=Path,required=True,help="binding-shortcuts directory")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    res=a.prior/"results"
    a.out.mkdir(parents=True,exist_ok=True)
    inputs={r["id"]:r for r in json.loads((a.prior/"data"/"inputs.json").read_text())}
    focal=[r for r in read(res/"01_name_attention.csv") if r["slot"]=="0" and r["condition"] in ("A","C")]
    readout={}
    for r in read(res/"02_fixed_query_digit_keys.csv"):
        readout.setdefault(r["note_id"],[]).append(r)
    rows=[]
    for r in focal:
        q=readout[r["note_id"]];assert len(q)==2 and {x["target_slot"] for x in q}=={"0","1"}
        peers={inputs[inputs[x["id"]]["key_peer"]]["note_id"] for x in q}
        assert len(peers)==1
        assert all(x["condition"]==r["condition"] and x["lang"]==r["lang"] for x in q)
        assert r["owner_visible"]=="True" and (r["distractor_visible"]=="True")== (r["condition"]=="C")
        rows.append(dict(note_id=r["note_id"],peer_note_id=next(iter(peers)),lang=r["lang"],condition=r["condition"],
                         frame=int(r["frame"]),order=int(r["order"]),digit_order=int(r["digit_order"]),
                         owner=r["owner"],amount=int(r["amount"]),owner_mass=float(r["owner_mass"]),
                         distractor_mass=float(r["distractor_mass"]),gap=float(r["owner_mass"])-float(r["distractor_mass"]),
                         first_key=np.mean([float(x["key_swap_first"]) for x in q]),
                         both_keys=np.mean([float(x["key_swap_both"]) for x in q]),
                         first_key_focal_query=next(float(x["key_swap_first"]) for x in q if x["target_slot"]=="0")))
    pairs=pairmean(rows)
    out={}
    for c in ("A","C"):
        for l in ("en","bg"):
            x=[r for r in rows if (r["condition"],r["lang"])==(c,l)]
            v=[r for r in pairs if (r["condition"],r["lang"])==(c,l)]
            assert len(x)==32 and len(v)==16
            out[f"{c}_{l}"]={y:metrics(x,v,y) for y in ("first_key","both_keys","first_key_focal_query")}
    # Standardize separately in EN and BG, rather than letting score scale dominate pooling.
    pooled={}
    for c in ("A","C"):
        for endpoint in ("first_key","both_keys","first_key_focal_query"):
            parts=[]
            for l in ("en","bg"):
                rr=[r for r in pairs if r["condition"]==c and r["lang"]==l]
                a0=np.array([[r["gap"],r[endpoint]] for r in rr])
                parts.append((a0-a0.mean(axis=0))/a0.std(axis=0))
            whole=np.concatenate(parts)
            pooled[f"{c}_{endpoint}"]=corr(whole[:,0],whole[:,1])
    null=chance(res)
    write(a.out/"per_note.csv",rows);write(a.out/"per_swap_pair.csv",pairs);write(a.out/"chance_benchmark.csv",null)
    (a.out/"summary.json").write_text(json.dumps(dict(correlations=out,within_language_standardized_pool=pooled,chance=null),indent=2,allow_nan=False)+"\n")
    lines=["# Retrospective per-note comparison","",
           "Primary x: L10H3 mass on the first duration's owner minus mass on the distractor, summed over drug-name subwords. In A the distractor is future-masked; its zero mass does not measure discrimination. In C both names are visible and the distractor is closer.",
           "Primary y: donorward L11H2 fixed-query score change from swapping only the focal first digit key, averaging the two fixed-question arms of each note. Secondary y swaps both digit keys. A separate sensitivity uses only the first-owner query.",
           "", "## Within-condition correlations", "",
           "Raw notes are descriptive. Reciprocal name-swap notes share a key contrast; pair means use one point per swap pair. Pair adjusted correlations partial out frame and digit order. The interval resamples all pair observations in a frame; leave-one-frame-out ranges assess sensitivity. Eight frames are too few for claims of a general relationship.",
           "", "| Condition / language | Key measure | Note Pearson / Spearman | Pair Pearson / Spearman | Pair adjusted Pearson | Pair frame-bootstrap 95% | Leave-one-frame-out pair Pearson |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for key,v in out.items():
        for ep in ("first_key","both_keys","first_key_focal_query"):
            r=v[ep]
            f=lambda x:f"{x:+.2f}" if x is not None else "n/a"
            lines.append(f"| {key} | {ep} | {f(r['note_pearson'])} / {f(r['note_spearman'])} | "
                         f"{f(r['pair_pearson'])} / {f(r['pair_spearman'])} | {f(r['pair_adjusted_frame_and_digit'])} | "
                         f"{' to '.join(map(f,r['pair_frame_bootstrap_95']))} | {' to '.join(map(f,r['pair_leave_one_frame_out_range']))} |")
    lines += ["",
              "Pooling languages only after centering and rescaling each language gives pair r "
              f"{pooled['A_first_key']:+.2f} in A and {pooled['C_first_key']:+.2f} in C for the first key, "
              f"and {pooled['A_both_keys']:+.2f} / {pooled['C_both_keys']:+.2f} for the secondary two-key contrast. "
              "Frame-, digit- and order-adjusted note values and adjusted leave-one-frame checks are in summary.json. "
              "Association here is not a causal mediation estimate and can be high while the mean signal and task accuracy are near zero.",
              "", "## Chance benchmark for unrestricted greedy behavior", "",
              "Two independent fair draws of 4/7 per note would give 1/4 chance of getting both queries right, or 8/32 expected. The actual model outputs are deterministic, can be correlated within note and across frame variants, and require the right unit too: these exact binomial p-values are **descriptive reference values**, not calibrated inference. A fixed-first-slot predictor gets 0/32 both correct for every cell. In C the observed well-formed outputs always chose the first duration.",
              "", "| Condition | Language | Both correct | Fair 8/32 | Lower tail p | Upper tail p | Exact two-sided p |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for r in null:
        lines.append(f"| {r['condition']} | {r['lang']} | {r['both_correct']}/32 | 8/32 | {r['binom_below_inclusive']:.4g} | "
                     f"{r['binom_above_inclusive']:.4g} | {r['binom_exact_two_sided']:.4g} |")
    lines += ["", "No model was rerun for this retrospective analysis.",""]
    (a.out/"REPORT.md").write_text("\n".join(lines))
    from matplotlib import use
    use("Agg")
    import matplotlib.pyplot as plt
    for endpoint,key_label,title,filename in (
        ("first_key","first-key","Primary: first-digit name attention vs. first-key shift","focal_attention_vs_fixed_q_key.png"),
        ("both_keys","two-key","Secondary: first-digit name attention vs. both-key shift","secondary_attention_vs_two_key.png"),
    ):
        fig,ax=plt.subplots(2,2,figsize=(10.5,7.2),layout="constrained")
        for j,c in enumerate(("A","C")):
            for i,l in enumerate(("en","bg")):
                z=ax[j,i]
                r=[r for r in rows if (r["lang"],r["condition"])==(l,c)]
                v=[r for r in pairs if (r["lang"],r["condition"])==(l,c)]
                m=out[f"{c}_{l}"][endpoint]
                cmap=plt.get_cmap("tab10")
                for t in range(8):
                    sub=[u for u in r if u["frame"]==t]
                    vp=[u for u in v if u["frame"]==t]
                    z.scatter([u["gap"] for u in sub],[u[endpoint] for u in sub],s=22,color=cmap(t),alpha=.42)
                    z.scatter([u["gap"] for u in vp],[u[endpoint] for u in vp],s=30,c=[cmap(t)],edgecolors="#283749",
                              linewidths=.6,marker="D",alpha=.92)
                z.axhline(0,color="#64748b",lw=.8);z.axvline(0,color="#64748b",lw=.7)
                z.set_title(f"{c} · {'English' if l=='en' else 'Bulgarian'}  |  pair r={m['pair_pearson']:+.2f}",loc="left",weight="bold")
                z.set_xlabel("Owner − distractor attention mass")
                z.set_ylabel(f"Fixed-Q {key_label} score shift")
                z.spines[["top","right"]].set_visible(False)
        fig.suptitle(f"{title}\nCircles: notes. Diamonds: swap-pair means. Colors: frames. Axis scales differ.",fontsize=14)
        fig.savefig(a.out/filename,dpi=180,facecolor="white")
        plt.close(fig)


if __name__=="__main__":
    main()
