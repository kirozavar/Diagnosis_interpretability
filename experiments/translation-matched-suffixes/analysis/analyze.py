"""Translation-matched suffix analysis. No model inference."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np

LANGS=("en","bg")
LENGTHS=(6,13,20)
METRICS=("second_margin_shift","both_exact_gain","second_exact_gain","second_qk_shift","second_top_digit_gain")


def write(path,rows):
    cols=list(dict.fromkeys(k for r in rows for k in r))
    if not cols: raise ValueError(f"No records for {path}")
    with path.open("w",encoding="utf-8",newline="") as f:
        q=csv.DictWriter(f,fieldnames=cols);q.writeheader();q.writerows(rows)


def bit(x):
    v=str(x).strip().lower()
    if v in ("1","true"):return True
    if v in ("0","false"):return False
    raise ValueError(f"Unrecognized boolean: {x}")


def load(path):
    with path.open(encoding="utf-8",newline="") as f:
        a=list(csv.DictReader(f))
    seen=set()
    for r in a:
        if r["id"] in seen: raise ValueError(f"Duplicate row ID {r['id']}")
        seen.add(r["id"])
        for k in ("cue_shift","target_slot"):r[k]=int(r[k])
        if r["cue_shift"] not in (0,*LENGTHS) or r["target_slot"] not in (0,1) or r["lang"] not in LANGS:
            raise ValueError(f"Invalid condition {r}")
        for k in ("margin","qk_margin"):
            r[k]=float(r[k])
            if not np.isfinite(r[k]):raise ValueError(f"Nonfinite {k} for {r['id']}")
        for k in ("top_digit_correct","exact_correct"):r[k]=bit(r[k])
        p=r.get("phrase_id") or ""
        if r["cue_shift"] and not p:raise ValueError(f"No phrase ID for {r['id']}")
        r["phrase_id"]=p if r["cue_shift"] else "bare"
    return a


def pairify(rows):
    by=defaultdict(dict)
    for r in rows:
        key=tuple(r[k] for k in ("cohort","lang","base_id","cue_shift","phrase_id"))
        s=r["target_slot"]
        if s in by[key]:raise ValueError(f"Duplicate slot for {key}")
        by[key][s]=r
    arms=defaultdict(dict)
    for k,z in by.items():
        cohort,lang,base_id,shift,p=k
        if set(z)!={0,1}:raise ValueError(f"Missing target query {k}")
        if z[0]["template"]!=z[1]["template"]:raise ValueError(f"Query pair has mismatched template {k}")
        if z[0]["arm"]!=z[1]["arm"]:raise ValueError(f"Query pair has mismatched arm {k}")
        arms[cohort,lang,base_id][shift,p]=z
    baselines=[]; trans=[]; design=None
    for (cohort,lang,base_id),zz in arms.items():
        if design is not None and set(zz)!=design:
            raise ValueError(f"Missing or different phrase cells for {cohort}/{lang}/{base_id}")
        design=set(zz)
        bare=zz.get((0,"bare"))
        if bare is None:raise ValueError(f"Missing paired bare row for {base_id}")
        template=bare[1]["template"]
        def both(z): return z[0]["exact_correct"] and z[1]["exact_correct"]
        meta=dict(cohort=cohort,lang=lang,base_id=base_id,template=template)
        baselines.append({**meta,"bare_second_margin":bare[1]["margin"],"bare_both_exact":both(bare),
                          "bare_second_exact":bare[1]["exact_correct"]})
        for (shift,phrase),z in zz.items():
            if not shift: continue
            if z[1]["template"]!=template:raise ValueError(f"Frame changed within note {base_id}")
            bm,pm=bare[1]["margin"],z[1]["margin"]
            trans.append({**meta,"cue_shift":shift,"phrase_id":phrase,"arm":z[1]["arm"],"category":z[1]["category"],
                          "bare_both_exact":both(bare),"arm_both_exact":both(z),"both_exact_gain":int(both(z))-int(both(bare)),
                          "bare_second_exact":bare[1]["exact_correct"],"arm_second_exact":z[1]["exact_correct"],
                          "second_exact_gain":int(z[1]["exact_correct"])-int(bare[1]["exact_correct"]),
                          "bare_second_margin":bm,"arm_second_margin":pm,"second_margin_shift":pm-bm,
                          "second_margin_flip_up":bm<=0 and pm>0,"second_margin_flip_down":bm>0 and pm<=0,
                          "second_qk_shift":z[1]["qk_margin"]-bare[1]["qk_margin"],
                          "second_top_digit_gain":int(z[1]["top_digit_correct"])-int(bare[1]["top_digit_correct"])})
    if not design or {k[0] for k in design if k[0]}!=set(LENGTHS):
        raise ValueError("Fully paired records required at each of +6/+13/+20")
    counts={d:sum(int(d==l) for l,_ in design) for d in LENGTHS}
    if any(n<3 for n in counts.values()):
        raise ValueError(f"Expected at least three phrases per tested length: {counts}")
    # Reuse of the same phrase identifier for different lengths is allowed: the
    # inferential unit remains the semantic phrase at a named displacement.
    return baselines,trans,counts


def phrase_summary(trans):
    by=defaultdict(list)
    for r in trans:
        by[r["cue_shift"],r["phrase_id"],r["lang"]].append(r)
    result=[]
    comps=[]
    for (d,p,lang),a in sorted(by.items()):
        category={r["category"] for r in a}
        if len(category)!=1: raise ValueError(f"{d}/{p}/{lang}: multiple categories")
        r=dict(cue_shift=d,phrase_id=p,lang=lang,category=category.pop(),n_notes=len(a),
               n_frames=len({(c["cohort"],c["template"]) for c in a}),
               bare_both_exact=sum(c["bare_both_exact"] for c in a),
               arm_both_exact=sum(c["arm_both_exact"] for c in a),
               both_exact_gain_count=sum(c["both_exact_gain"]>0 for c in a),both_exact_loss_count=sum(c["both_exact_gain"]<0 for c in a),
               second_exact_gain_count=sum(c["second_exact_gain"]>0 for c in a),second_exact_loss_count=sum(c["second_exact_gain"]<0 for c in a),
               second_margin_flip_up=sum(c["second_margin_flip_up"] for c in a),second_margin_flip_down=sum(c["second_margin_flip_down"] for c in a),
               median_second_margin_shift=float(np.median([c["second_margin_shift"] for c in a])))
        for v in METRICS:r[v]=float(np.mean([c[v] for c in a]))
        result.append(r)
    look={(a["cue_shift"],a["phrase_id"],a["lang"]):a for a in result}
    for d,p in sorted({k[:2] for k in look}):
        en,bg=(look[d,p,l] for l in LANGS)
        if en["category"]!=bg["category"]: raise ValueError(f"Unmatched category for {d}/{p}")
        out=dict(cue_shift=d,phrase_id=p,category=en["category"])
        for k in METRICS:
            for tag,v in (("en",en[k]),("bg",bg[k]),("bg_minus_en",bg[k]-en[k])):
                out[tag+"_"+k]=v
        out["second_margin_bg_gain_en_drop"]=bg["second_margin_shift"]>0>en["second_margin_shift"]
        out["both_exact_bg_gain_en_drop"]=bg["both_exact_gain"]>0>en["both_exact_gain"]
        comps.append(out)
    return result,comps


def by_length(phrase_rows):
    f=defaultdict(list)
    for r in phrase_rows:f[r["cue_shift"],r["lang"]].append(r)
    results=[]
    for d in LENGTHS:
        group={}
        for l in LANGS:
            a=f[d,l]
            z=dict(cue_shift=d,language_or_contrast=l,n_phrases=len(a))
            for k in METRICS:
                v=np.array([r[k] for r in a])
                z.update({k:float(v.mean()),f"{k}_n_positive":int((v>0).sum()),
                          f"{k}_n_negative":int((v<0).sum()),f"{k}_n_zero":int((v==0).sum())})
            results.append(z);group[l]=z
        results.append(dict(cue_shift=d,language_or_contrast="bg_minus_en",n_phrases=len(f[d,"en"]),
                            **{k:group["bg"][k]-group["en"][k] for k in METRICS}))
    return results


def balanced(phrase_rows,drop=None):
    f=defaultdict(list)
    for r in phrase_rows:
        key=r["cue_shift"],r["phrase_id"]
        if key==drop:continue
        f[r["cue_shift"],r["lang"]].append(r)
    b={}
    for l in LANGS:
        b[l]={k:float(np.mean([np.mean([r[k] for r in f[d,l]]) for d in LENGTHS])) for k in METRICS}
    b["bg_minus_en"]={k:b["bg"][k]-b["en"][k] for k in METRICS}
    return b


def bootstrap(trans,point,draws=4999):
    structure={}
    note_cells=defaultdict(list)
    for r in trans:
        l=r["lang"];f=r["cohort"],r["template"];p=r["cue_shift"],r["phrase_id"]
        note_cells[l,p,f].append(r)
        structure.setdefault(l,set()).add(f)
    if structure["en"]!=structure["bg"]:
        raise ValueError(f"Shared cross-language template IDs required, got {structure}")
    ordered=sorted(structure["en"])
    strata=[[i for i,f in enumerate(ordered) if f[0]==c] for c in sorted({f[0] for f in ordered})]
    nF=len(ordered)
    prs={d:sorted({p for _,p,_ in note_cells if p[0]==d}) for d in LENGTHS}
    X={}
    W=np.empty((2,nF),float)
    for li,l in enumerate(LANGS):
        for fi,f in enumerate(ordered):
            cc={len(note_cells[l,p,f]) for d in LENGTHS for p in prs[d]}
            if len(cc)!=1 or 0 in cc:raise ValueError(f"Unbalanced phrase/frame cells for {l}/{f}")
            W[li,fi]=cc.pop()
    for d,p in prs.items():
        X[d]=np.array([[[np.mean([[z[m] for m in METRICS] for z in note_cells[l,k,f]],axis=0)
                         for f in ordered] for k in p] for l in LANGS])
    rng=np.random.default_rng(20261203)
    # Use shared matched phrase draws and shared design-frame draws for both languages.
    # Within each original/fresh cohort, entire frames (all note variants) are resampled.
    frame_draw=np.column_stack([np.asarray(v)[rng.integers(len(v),size=(draws,len(v)))] for v in strata])
    ph_draw={d:rng.integers(len(prs[d]),size=(draws,len(prs[d]))) for d in LENGTHS}
    result=[]
    for method in ("phrases_only","frames_only","crossed_phrases_and_frames"):
        block=[]
        fi=(frame_draw if method!="phrases_only" else np.broadcast_to(np.arange(nF),(draws,nF)))
        for d in LENGTHS:
            pi=(ph_draw[d] if method!="frames_only" else np.broadcast_to(np.arange(len(prs[d])),(draws,len(prs[d]))))
            a=X[d][:,pi[:,:,None],fi[:,None,:],:]  # language × draw × phrase × frame × metric
            w=W[:,fi][:,:,None,:,None]
            means=(a*w).sum(axis=3)/w.sum(axis=3)
            block.append(means.mean(axis=2))
        block=np.mean(block,axis=0)
        dif=block[1]-block[0]
        for tag,z in (("en",block[0]),("bg",block[1]),("bg_minus_en",dif)):
            for i,k in enumerate(METRICS):
                lo,hi=np.quantile(z[:,i],[.025,.975])
                result.append(dict(language_or_contrast=tag,metric=k,method=method,point=point[tag][k],
                                   lower95=float(lo),upper95=float(hi),n_draws=draws,n_frames=nF,
                                   n_phrase_length_cells=sum(len(v) for v in prs.values())))
    return result


def leave_one(phrase_rows):
    ll=[]
    for d,p in sorted({(x["cue_shift"],x["phrase_id"]) for x in phrase_rows}):
        take=balanced(phrase_rows,drop=(d,p))
        for l,v in take.items():
            ll.append(dict(dropped_shift=d,dropped_phrase=p,language_or_contrast=l,**v))
    return ll


def plot(out,ph):
    from matplotlib import use
    use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    colors=dict(en="#087d87",bg="#b75623")
    names=dict(en="English",bg="Bulgarian")
    lookup={(r["cue_shift"],r["phrase_id"],r["lang"]):r for r in ph}
    for metric,fl,ylabel,title in (
        ("second_margin_shift","translation_second_margin.png","Paired second-digit logit shift",
         "Translated suffixes: second-digit margin"),
        ("both_exact_gain","translation_exact.png","Net paired exact gain (both queries)",
         "Translated suffixes: exact greedy extraction"),
    ):
        fig,aa=plt.subplots(1,3,figsize=(11.5,4.6),sharey=True,layout="constrained")
        for a,d in zip(aa,LENGTHS):
            prs=sorted({r["phrase_id"] for r in ph if r["cue_shift"]==d})
            xx=np.arange(len(prs))
            for j,p in enumerate(prs):
                v=[lookup[d,p,l][metric] for l in LANGS]
                a.plot([j-.12,j+.12],v,color="#b5bdc6",linewidth=1,zorder=1)
            for i,l in enumerate(LANGS):
                v=[lookup[d,p,l][metric] for p in prs]
                a.scatter(xx+(-.12 if i==0 else .12),v,color=colors[l],marker="o" if i==0 else "D",
                          s=42,label=names[l],zorder=3)
                a.axhline(np.mean(v),color=colors[l],lw=1,ls=":",alpha=.7)
            a.set_title(f"+{d} tokens",weight="bold")
            a.set_xticks(xx,prs,rotation=35,ha="right",fontsize=9)
            a.set_xlim(-.4,len(xx)-.6)
            a.axhline(0,color="#64748b",lw=.8,zorder=0)
            a.grid(axis="y",alpha=.20)
            a.spines[["top","right"]].set_visible(False)
            if metric=="both_exact_gain": a.yaxis.set_major_formatter(PercentFormatter(1))
        aa[0].set_ylabel(ylabel);aa[0].legend(frameon=False,fontsize=9)
        fig.suptitle(title,fontsize=15,weight="bold")
        fig.supxlabel("Matched phrase IDs; dotted lines show the language mean at each length",fontsize=9)
        fig.savefig(out/fl,dpi=180,facecolor="white");plt.close(fig)


def markdown(baseline,summary,comp,point,interval,loo,counts,length_stats,categories,cohorts):
    nums={l:sum(r["lang"]==l for r in baseline) for l in LANGS}
    bare={l:sum(r["lang"]==l and r["bare_both_exact"] for r in baseline) for l in LANGS}
    margins={l:np.array([r["bare_second_margin"] for r in baseline if r["lang"]==l]) for l in LANGS}
    baseline_note="Bare second-digit margins: "+"; ".join(
        f"{l.upper()} median {np.median(x):+.3f}, {(x<0).sum()}/{len(x)} below zero"
        for l,x in margins.items())+"."
    vals={(r["language_or_contrast"],r["metric"],r["method"]):r for r in interval}
    sizes=", ".join(f"{n} at +{d}" for d,n in counts.items())
    s=["# Translation-matched suffix robustness","",
       f"{nums['en']} English and {nums['bg']} Bulgarian notes. Bare exact correct on both queries: {bare['en']}/{nums['en']} EN and {bare['bg']}/{nums['bg']} BG. Matched phrase cells: {sizes}.",
       baseline_note,"",
       "Each suffix outcome is paired to the bare outcome for the same note. Main behavioral endpoint requires exact greedy amount and unit for both queries. Forced margin is a separate endpoint, measured on the second-duration query.",
       "",
       "## Length-balanced effects",
       "",
       "Each length gets one-third weight, and phrases get equal weight within length. The interval shown resamples matched phrases within length and full design frames within cohort, jointly across languages. It is descriptive for this synthetic phrase/frame sample, not a population-wide confidence claim.",
       "",
       "| Endpoint | English (crossed 95% interval) | Bulgarian | BG − EN |",
       "|---|---:|---:|---:|"]
    for k in ("second_margin_shift","both_exact_gain","second_exact_gain","second_qk_shift"):
        f=(lambda x:f"{x:+.1%}") if "exact" in k else (lambda x:f"{x:+.3f}")
        v=[vals[l,k,"crossed_phrases_and_frames"] for l in (*LANGS,"bg_minus_en")]
        s.append(f"| {k} | "+" | ".join(f"{f(x['point'])} [{f(x['lower95'])}, {f(x['upper95'])}]" for x in v)+" |")
    s += ["", "## Effects at each length", "",
          "| Shift | Language | Mean second margin (positive/negative/zero phrase counts) | Net both-query exact gain (positive/negative/zero) |",
          "|---:|---|---:|---:|"]
    for r in length_stats:
        l=r["language_or_contrast"]
        def counts_of(k):
            return " / ".join(str(r[f"{k}_n_{x}"]) for x in ("positive","negative","zero")) if l in LANGS else "–"
        s.append(f"| {r['cue_shift']} | {l} | {r['second_margin_shift']:+.3f} ({counts_of('second_margin_shift')}) | "
                 f"{r['both_exact_gain']:+.1%} ({counts_of('both_exact_gain')}) |")
    if categories:
        s += ["","## Secondary topic check (length-balanced)","",
              "Clinical and neutral are separately averaged across the three displacements. Each topic has only a few wordings; this is descriptive.",
              "", "| Topic | EN second margin | BG second margin | EN exact gain | BG exact gain |",
              "|---|---:|---:|---:|---:|"]
        for c,b in categories.items():
            s.append(f"| {c} | {b['en']['second_margin_shift']:+.3f} | {b['bg']['second_margin_shift']:+.3f} | "
                     f"{b['en']['both_exact_gain']:+.1%} | {b['bg']['both_exact_gain']:+.1%} |")
    if len(cohorts)>1:
        s += ["","## Secondary cohort check (length-balanced)","",
              "| Cohort | EN second margin | BG second margin | EN exact gain | BG exact gain |",
              "|---|---:|---:|---:|---:|"]
        for c,b in cohorts.items():
            s.append(f"| {c} | {b['en']['second_margin_shift']:+.3f} | {b['bg']['second_margin_shift']:+.3f} | "
                     f"{b['en']['both_exact_gain']:+.1%} | {b['bg']['both_exact_gain']:+.1%} |")
    s += ["", "## Each translation pair", "",
          "| Shift | Phrase ID | EN margin | BG margin | EN exact gain / loss | BG exact gain / loss |",
          "|---:|---|---:|---:|---:|---:|"]
    lookup={(r["cue_shift"],r["phrase_id"],r["lang"]):r for r in summary}
    for r in comp:
        d,p=r["cue_shift"],r["phrase_id"]
        a,b=(lookup[d,p,l] for l in LANGS)
        s.append(f"| {d} | {p} | {a['second_margin_shift']:+.3f} | {b['second_margin_shift']:+.3f} | "
                 f"{a['both_exact_gain_count']} / {a['both_exact_loss_count']} | {b['both_exact_gain_count']} / {b['both_exact_loss_count']} |")
    s += ["", "## Direction and leave-one-wording-out", "",
          f"The two signs line up as BG positive and EN negative for {sum(r['second_margin_bg_gain_en_drop'] for r in comp)}/{len(comp)} phrase pairs on margin, and {sum(r['both_exact_bg_gain_en_drop'] for r in comp)}/{len(comp)} on both-query exact behavior.",
          "",
          "| Language / contrast | Leave-one-phrase-out second-margin range | Leave-one-phrase-out exact range |",
          "|---|---:|---:|"]
    for l in (*LANGS,"bg_minus_en"):
        r=[v for v in loo if v["language_or_contrast"]==l]
        a=[v["second_margin_shift"] for v in r];b=[v["both_exact_gain"] for v in r]
        s.append(f"| {l} | {min(a):+.3f} to {max(a):+.3f} | {min(b):+.1%} to {max(b):+.1%} |")
    s += ["","Phrase-only and frame-only interval columns are supplied separately in bootstrap.csv. A matched translation controls broad intended meaning and token count, not word choice, absolute prompt geometry, token identities, or base-model language competence. No model was run by this analysis script.",""]
    return "\n".join(s)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--draws",type=int,default=4999)
    p.add_argument("--no-plots",action="store_true")
    a=p.parse_args()
    if a.draws<1: p.error("--draws must be positive")
    base,trans,counts=pairify(load(a.input))
    ph,cmp=phrase_summary(trans)
    point=balanced(ph)
    lstats=by_length(ph)
    b=bootstrap(trans,point,a.draws)
    category_stats={}
    for c in sorted({r["category"] for r in ph}):
        rr=[r for r in ph if r["category"]==c]
        if {r["cue_shift"] for r in rr}==set(LENGTHS):
            category_stats[c]=balanced(rr)
    cohort_stats={}
    for c in sorted({r["cohort"] for r in trans}):
        rr=[r for r in trans if r["cohort"]==c]
        if {r["lang"] for r in rr}==set(LANGS):
            cohort_stats[c]=balanced(phrase_summary(rr)[0])
    lo=leave_one(ph)
    a.out.mkdir(parents=True,exist_ok=True)
    for fn,data in (("bare_notes.csv",base),("per_paired_note.csv",trans),("per_phrase.csv",ph),("matched_phrase_contrasts.csv",cmp),
                    ("bootstrap.csv",b),("leave_one_phrase_out.csv",lo),("by_length.csv",lstats)):
        write(a.out/fn,data)
    result=dict(n_notes_by_language={l:sum(r["lang"]==l for r in base) for l in LANGS},phrase_counts_by_length=counts,
                estimate=point,bootstrap=b,by_length=lstats,by_category_length_balanced=category_stats,by_cohort_length_balanced=cohort_stats,per_phrase=ph,phrase_contrasts=cmp,leave_one_phrase_out=lo)
    (a.out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    (a.out/"REPORT.md").write_text(markdown(base,ph,cmp,point,b,lo,counts,lstats,category_stats,cohort_stats),encoding="utf-8")
    if not a.no_plots:plot(a.out,ph)


if __name__=="__main__":
    main()
