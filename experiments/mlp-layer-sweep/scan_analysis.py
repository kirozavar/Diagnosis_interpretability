"""Discovery/holdout analysis of bilingual duration-deletion SAE scans."""
import argparse
import csv
import json
from itertools import permutations
from math import factorial, prod
import os
import re
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

LANGS = ("bg", "en")
HOLDOUT = {7, 8, 10, 11, 13, 15, 16, 20}
REGIONS = ("phrase_mean", "phrase_max", "suffix", "last", "symptom_max")
EPS = 1e-8


def as_str(x):
    return x.decode() if isinstance(x, bytes) else str(x)


def case_num(x):
    m = re.search(r"([0-9]+)$", x)
    if not m:
        raise ValueError(f"No case number in ID {x!r}")
    return int(m[1])


def unit_metadata(path):
    notes = [json.loads(v) for v in path.read_text(encoding="utf-8").splitlines() if v.strip()]
    meta = {}
    seen = set()
    for r in notes:
        i = str(r["case_id"])
        k = (i, r["lang"])
        if k in seen:
            raise ValueError(f"Duplicate metadata row {k}")
        seen.add(k)
        u = r["unit"]
        if i in meta and meta[i] != u:
            raise ValueError(f"Units differ for {i}")
        meta[i] = u
    if seen != {(i,l) for i in meta for l in LANGS}:
        raise ValueError("Expected bilingual metadata for each case")
    return meta


def read_layer(path, meta):
    with np.load(path,allow_pickle=False) as a:
        keys = [(as_str(i),as_str(l)) for i,l in zip(a["ids"],a["langs"],strict=True)]
        if len(set(keys)) != len(keys) or set(keys) != {(i,l) for i in meta for l in LANGS}:
            raise ValueError(f"{path}: IDs do not agree with bilingual metadata")
        ids = sorted(meta, key=case_num)
        bykey = {k:i for i,k in enumerate(keys)}
        order = np.array([[bykey[i,l] for i in ids] for l in LANGS])
        names = ["phrase_mean","phrase_max","suffix_pos","suffix_neg","last_pos","last_neg"]
        if {"symptom_max_pos","symptom_max_neg"} <= set(a.files):
            names += ["symptom_max_pos","symptom_max_neg"]
        mats = {}
        for name in names:
            x = a[name].astype(np.float32,copy=False)
            if x.ndim != 2 or x.shape[0] != len(keys) or not x.shape[1]:
                raise ValueError(f"{path}: invalid shape for {name}: {x.shape}")
            finite = np.isfinite(x).all(axis=1)
            if not name.startswith("symptom_max") and not finite.all():
                raise ValueError(f"{path}: nonfinite row in {name}")
            if np.any(x[finite] < -EPS):
                raise ValueError(f"{path}: negative SAE activations in {name}")
            mats[name] = x[order]
        if len({x.shape[-1] for x in mats.values()}) != 1:
            raise ValueError(f"{path}: inconsistent SAE dimensions")
    return ids, mats


def normalize_rows(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norm, where=norm > EPS, out=np.zeros_like(x))


def similarity(x, units, rng, draws, same_unit=False, center=False):
    """Compare exact pair cosine to a row-weighted alternative baseline."""
    finite = np.isfinite(x).all(axis=(0,2))
    x, units = x[:,finite], units[finite]
    if not len(units):
        return {"pairs":0}
    if center:
        x = x - x.mean(axis=1,keepdims=True)
    nz = (np.linalg.norm(x,axis=2) > EPS).all(axis=0)
    x, units = x[:,nz], units[nz]
    if same_unit:
        groups = [np.flatnonzero(units == u) for u in np.unique(units)]
        groups = [j for j in groups if len(j) >= 2]
    else:
        groups = [np.arange(len(units))] if len(units) >= 2 else []
    n = sum(len(j) for j in groups)
    if not n:
        return {"pairs":0}
    a,b = normalize_rows(x)
    sim = (a @ b.T).astype(np.float64)
    matched_sum, unmatched_sum = 0., 0.
    exact = bool(draws and prod(factorial(len(j)) for j in groups) <= 10000)
    perm_sums = np.zeros(1 if exact else draws)
    for j in groups:
        s = sim[np.ix_(j,j)]
        k = np.arange(len(j))
        matched_sum += float(s.diagonal().sum())
        unmatched_sum += float(s[~np.eye(len(j),dtype=bool)].sum())/(len(j)-1)
        if draws:
            if exact:
                perms = np.array(list(permutations(k)),dtype=int)
                perm_sums=(perm_sums[:,None]+s[k,perms].sum(axis=1)[None,:]).ravel()
            else:
                perms = rng.permuted(np.broadcast_to(k,(draws,len(k))).copy(),axis=1)
                perm_sums += s[k,perms].sum(axis=1)
    n_ge = np.sum(perm_sums >= matched_sum-1e-7)
    return {"pairs":n, "matched":matched_sum/n, "unmatched":unmatched_sum/n,
            "gap":(matched_sum-unmatched_sum)/n,
            "p_one_sided":float(n_ge/len(perm_sums) if exact else (1+n_ge)/(1+draws)) if draws else None,
            "n_permutations":len(perm_sums), "exact_permutation":exact}


def probe(delta, train, test):
    """Paired linear ranker: sign-balanced orientations, only one source case per pair."""
    result = {}
    for li,name in enumerate(("bg_to_en","en_to_bg")):
        x = delta[li,train]
        y = delta[1-li,test]
        x = normalize_rows(x[np.isfinite(x).all(axis=1)])
        y = normalize_rows(y[np.isfinite(y).all(axis=1)])
        if not len(x) or not len(y):
            result[name] = {"n":len(y)}
            continue
        clf = LogisticRegression(C=1.,fit_intercept=False,max_iter=400)
        clf.fit(np.vstack([x,-x]),np.repeat([1,0],len(x)),
                sample_weight=np.full(2*len(x),.5))
        score = clf.decision_function(y)
        wins = int(np.sum(score>EPS)); ties=int(np.sum(np.abs(score)<=EPS))
        result[name] = {"n":len(score),"train_n":len(x),"wins":wins,"ties":ties,
                        "accuracy":float((wins+.5*ties)/len(score)),
                        "mean_score":float(score.mean())}
    return result


def signed_candidates(layer, region, delta, train, test, top):
    d,h = delta[:,train],delta[:,test]
    d = d[:,np.isfinite(d).all(axis=(0,2))]
    h = h[:,np.isfinite(h).all(axis=(0,2))]
    if not d.shape[1] or not h.shape[1]:
        return []
    out = []
    for sign in (-1,1):
        m = (sign*d).mean(axis=1)
        s = (sign*d > EPS).mean(axis=1)
        strength, support = m.min(axis=0), s.min(axis=0)
        order = np.lexsort((np.arange(len(strength)),-support,-strength))
        k = [i for i in order if strength[i] > EPS and support[i]>=.5][:top]
        for j,i in enumerate(k,1):
            values = {"layer":layer, "region":region, "kind":"delta", "feature":int(i),
                      "discovery_rank_in_direction":j,"direction":"increase" if sign>0 else "decrease"}
            for t,x in (("discovery",d),("holdout",h)):
                for li,l in enumerate(LANGS):
                    v=x[li,:,i]
                    values.update({f"{t}_{l}_mean":float(v.mean()),
                                   f"{t}_{l}_support":float(np.mean(sign*v>EPS)),
                                   f"{t}_{l}_n":len(v)})
            values["holdout_confirmed"] = all(values[f"holdout_{l}_support"] > .5 and
                sign*values[f"holdout_{l}_mean"] > EPS for l in LANGS)
            out.append(values)
    return out


def span_candidates(layer, region, x, train, test, top):
    d,h = x[:,train],x[:,test]
    m = d.mean(axis=1).min(axis=0)
    s = (d > EPS).mean(axis=1).min(axis=0)
    order = np.lexsort((np.arange(len(m)),-s,-m))
    out = []
    for j,i in enumerate([i for i in order if m[i]>EPS and s[i]>=.5][:top],1):
        v = {"layer":layer,"region":region,"kind":"span","feature":int(i),
             "discovery_rank_in_direction":j,"direction":"firing"}
        for t,xx in (("discovery",d),("holdout",h)):
            for li,l in enumerate(LANGS):
                z=xx[li,:,i]
                v.update({f"{t}_{l}_mean":float(z.mean()), f"{t}_{l}_support":float(np.mean(z>EPS)),
                          f"{t}_{l}_n":len(z)})
        v["holdout_confirmed"] = all(v[f"holdout_{l}_support"]>.5 for l in LANGS)
        out.append(v)
    return out


def top_overlap(x, split, top=10):
    t = []
    for v in x[:,split]:
        m = v.mean(axis=0)
        order = np.lexsort((np.arange(len(m)),-m))
        t.append(set(i for i in order[:top] if m[i]>EPS))
    common=t[0]&t[1]
    return {"n":len(common),"jaccard":len(common)/len(t[0]|t[1]) if t[0]|t[1] else None}


def summarize(path, meta, rng, draws, top):
    layer = int(path.stem.split("_")[-1])
    ids,m = read_layer(path,meta)
    is_test = np.array([case_num(i) in HOLDOUT for i in ids])
    train,test = ~is_test,is_test
    if train.sum() != 12 or test.sum() != 8:
        raise ValueError(f"Expected original fixed 12/8 case split, got {train.sum()}/{test.sum()}")
    units = np.array([meta[i] for i in ids])
    ret,features = [],[]
    for region in REGIONS:
        local = region.startswith("phrase")
        if local:
            x = m[region]
        elif f"{region}_pos" in m:
            x = m[f"{region}_pos"] - m[f"{region}_neg"]
        else:
            continue
        row = {"layer":layer,"region":region,"width":m["phrase_mean"].shape[-1]}
        for split,s in (("discovery",train),("holdout",test)):
            for c,ctrl,center in (("all",False,False),("same_unit",True,False),("centered",False,True)):
                result=similarity(x[:,s],units[s],rng,draws,same_unit=ctrl,center=center)
                row.update({f"{split}_{c}_{k}":v for k,v in result.items()})
        if local:
            for split,s in (("discovery",train),("holdout",test)):
                row.update({f"{split}_top10_overlap_{k}":v for k,v in top_overlap(x,s).items()})
            f=span_candidates(layer,region,x,train,test,top)
        else:
            for name,metrics in probe(x,train,test).items():
                row.update({f"probe_{name}_{k}":v for k,v in metrics.items()})
            f=signed_candidates(layer,region,x,train,test,top)
        row["ranked_features"] = len(f)
        row["confirmed_features"] = sum(y["holdout_confirmed"] for y in f)
        features.extend(f)
        ret.append(row)
    return ret,features,[i for i,s in zip(ids,is_test) if s],[i for i,s in zip(ids,is_test) if not s]


def ordered_regions(rows, region):
    rank=[]
    for r in rows:
        if r["region"]!=region or "discovery_same_unit_gap" not in r:
            continue
        rank.append(r)
    return sorted(rank,key=lambda r:(-r["discovery_same_unit_gap"],r["layer"]))


def report(rows, n_layers, test_ids, features):
    lines=["# Layerwise bilingual duration-deletion scan","",
           f"Gemma 3 270M, Gemma Scope 2 MLP-output SAEs; {n_layers}/18 layers available.",
           "The 12 discovery cases rank layers and features; the same eight predefined translation pairs are held out for every layer.",
           "Held out: "+", ".join(test_ids)+".",
           "", "## Discovery-ranked layers", "",
           "Rank within each region by the discovery matched-minus-unmatched cosine among comparisons restricted to the same annotated duration unit.",
           "Holdout columns read out the rank without reordering. The same-unit holdout uses only strata with ≥2 cases.",
           "", "| Readout | Rank | Layer | Discovery same-unit gap | Holdout same-unit gap (pairs) | Holdout all-pair gap | BG→EN / EN→BG wins |",
           "|---|---:|---:|---:|---:|---:|---|"]
    def fmt(x):
        return f"{x:+.3f}" if x is not None else "n/a"
    for region in REGIONS:
        for i,r in enumerate(ordered_regions(rows,region)[:5],1):
            p = f"{r.get('probe_bg_to_en_wins','–')}/{r.get('probe_bg_to_en_n','–')} · {r.get('probe_en_to_bg_wins','–')}/{r.get('probe_en_to_bg_n','–')}" if not region.startswith("phrase") else "–"
            lines.append(f"| {region} | {i} | {r['layer']:02} | {fmt(r.get('discovery_same_unit_gap'))} | {fmt(r.get('holdout_same_unit_gap'))} ({r.get('holdout_same_unit_pairs',0)}) | {fmt(r.get('holdout_all_gap'))} | {p} |")
    lines += ["", "## Top discovery layer per readout: held-out cosine components", "",
              "| Readout | Layer | Same-unit matched | Same-unit unmatched | Exact/Monte Carlo p |",
              "|---|---:|---:|---:|---:|"]
    for region in REGIONS:
        order=ordered_regions(rows,region)
        if not order:
            continue
        r=order[0]
        p=r.get("holdout_same_unit_p_one_sided")
        p=f"{p:.4f}" if p is not None else "n/a"
        lines.append(f"| {region} | {r['layer']:02} | {fmt(r.get('holdout_same_unit_matched'))} | {fmt(r.get('holdout_same_unit_unmatched'))} | {p} |")
    lines += ["","## Feature screen","",
              "The tabular output identifies features by (layer, SAE feature ID). IDs are not comparable across SAEs.",
              "Shared span features are ranked by the weaker language’s activation mean; signed edit features by the weaker language’s desired-direction discovery mean. At least half the discovery pairs in each language must fire or change in that direction.",
              "Held-out confirmation means majority support in each language and direction-consistent means for deltas. It is not a multiple-testing-corrected significance claim.",
              "", "| Readout | Selected layer | Feature | Direction | BG / EN holdout mean | BG / EN holdout support | Confirmed |",
              "|---|---:|---:|---|---:|---:|---|"]
    for region in ("phrase_mean","suffix","last"):
        order=ordered_regions(rows,region)
        if not order:
            continue
        selected = order[0]["layer"]
        for f in features:
            if f["region"]!=region or f["layer"]!=selected or f["discovery_rank_in_direction"]>2:
                continue
            lines.append(f"| {region} | {selected:02} | {f['feature']} | {f['direction']} | "
                         f"{fmt(f['holdout_bg_mean'])} / {fmt(f['holdout_en_mean'])} | "
                         f"{f['holdout_bg_support']:.0%} / {f['holdout_en_support']:.0%} | "
                         f"{'yes' if f['holdout_confirmed'] else 'no'} |")
    for region in REGIONS:
        subset = [f for f in features if f["region"]==region]
        n = len(subset)
        h = sum(f["holdout_confirmed"] for f in subset)
        lines.append(f"\n- {region}: {n} discovery-selected feature/direction entries across layers; {h} repeated the criterion on holdout.")
    lines += ["", "## Interpretation", "",
              "- Phrase summaries describe the original note only; the deleted phrase has no counterpart to compare.",
              "- The downstream score uses original minus edited activations, not a feature-level causal intervention. Positions, tokenization, lexical overlap, grammar, and broader context can drive the effects.",
              "- Same-unit comparison controls for annotated hour/day/week/month units, not number, drug, token shape, or symptom. Shuffle p-values are one-sided, exploratory, and uncorrected. Small permutation spaces are enumerated exactly; small same-unit strata limit resolution.",
              "- Cross-language probe: a fixed logistic paired ranker learns from one language’s unit-L2 normalized original-minus-edited vectors on 12 source cases, then orders original versus edited over the other language’s eight independent cases. It does not measure note-level extraction, and 8/8 alone is weak after searching so many readouts.",
              "- Different SAE bases can change measured separability across layers. The ranking does not localize a causal circuit or establish performance on real clinical text."]
    return "\n".join(lines)+"\n"


def write_csv(path, rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    if not fields:
        fields=["layer","region"]
    with path.open("w",encoding="utf-8",newline="") as f:
        out=csv.DictWriter(f,fieldnames=fields)
        out.writeheader();out.writerows(rows)


def plot(path, rows):
    os.environ.setdefault("MPLCONFIGDIR","/tmp/duration-layer-mpl")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig,ax=plt.subplots(2,2,figsize=(11,6),layout="constrained")
    for a,region in zip(ax.ravel(),REGIONS[:4]):
        rr=sorted([r for r in rows if r["region"]==region],key=lambda r:r["layer"])
        xx=[r["layer"] for r in rr]
        for split,ls in (("discovery","-"),("holdout","--")):
            a.plot(xx,[r.get(f"{split}_same_unit_gap",np.nan) for r in rr],
                   label=split,ls=ls,marker="o",ms=3)
        a.axhline(0,color="grey",lw=.8);a.set_title(region.replace("_"," "))
        a.set_xticks(np.arange(18));a.set_xlabel("Layer");a.set_ylabel("Same-unit cosine gap")
        a.legend()
    fig.suptitle("Bilingual Gemma Scope 2 layer scan: matched − unmatched cosine")
    fig.savefig(path,dpi=160)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--acts",type=Path,required=True)
    p.add_argument("--out-dir",type=Path,required=True)
    p.add_argument("--allow-partial",action="store_true")
    p.add_argument("--permutations",type=int,default=4999)
    p.add_argument("--top",type=int,default=5)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    if args.permutations < 1 or args.top < 1:
        p.error("--top and --permutations must be positive")
    meta=unit_metadata(args.data)
    expected=[args.acts/f"layer_{i:02}.npz" for i in range(18)]
    paths=[q for q in expected if q.is_file()]
    if not paths or (len(paths)!=18 and not args.allow_partial):
        p.error(f"Found {len(paths)}/18 layer files; use --allow-partial for an incomplete scan")
    rows=[];features=[]
    with threadpool_limits(limits=2):
        for path in paths:
            # Give comparable layers the same shuffle draws for the same stratum sizes.
            a,b,hi,di=summarize(path,meta,np.random.default_rng(args.seed),args.permutations,args.top)
            rows.extend(a);features.extend(b)
    result={"layers":len(paths),"holdout_ids":hi,"discovery_ids":di,"seed":args.seed,
            "layer_metrics":rows,"candidates":features,
            "discovery_ranks":{r:[v["layer"] for v in ordered_regions(rows,r)] for r in REGIONS}}
    args.out_dir.mkdir(parents=True,exist_ok=True)
    write_csv(args.out_dir/"layer_metrics.csv",rows)
    write_csv(args.out_dir/"candidate_features.csv",features)
    (args.out_dir/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (args.out_dir/"report.md").write_text(report(rows,len(paths),hi,features),encoding="utf-8")
    plot(args.out_dir/"layer-profile.png",rows)
    print(args.out_dir/"report.md")


if __name__=="__main__":
    main()
