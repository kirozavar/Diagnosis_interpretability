"""Exploratory paired bilingual Gemma Scope activation analysis.

Positive/deleted note differences are paired by (case, language). The phrase
exists only in the positive text. Downstream effects can reflect meaning,
token positions, or changes in grammar rather than duration alone.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

LANGS = ("bg", "en")
EPS = 1e-8


def mean(x):
    return float(np.mean(x))


def vectors(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > EPS)


def paired_similarity(bg, en, rng, draws, center=False):
    if center:
        bg = bg - bg.mean(axis=0)
        en = en - en.mean(axis=0)
    ok = (np.linalg.norm(bg, axis=1) > EPS) & (np.linalg.norm(en, axis=1) > EPS)
    bg, en = bg[ok], en[ok]
    n = len(bg)
    if n < 2:
        return {"pairs": n, "excluded_zero_pairs": len(ok) - n}
    mat = vectors(bg) @ vectors(en).T
    i = np.arange(n)
    v = np.diag(mat)
    same = mean(v)
    other = mean(mat[~np.eye(n, dtype=bool)])
    random_means = np.mean(mat[i, rng.permuted(np.broadcast_to(i, (draws, n)).copy(), axis=1)], axis=1)
    return {"pairs": n, "excluded_zero_pairs": len(ok) - n, "matched_mean": same,
            "matched_median": float(np.median(v)), "unmatched_mean": other,
            "matched_minus_unmatched": same - other,
            "shuffle_p_one_sided": float((np.sum(random_means >= same - 1e-9) + 1) / (draws + 1)),
            "permutations": draws}


def directional(x, direction):
    return {
        "signed_mean": mean(x),
        "desired_sign_fraction": mean(direction*x > EPS),
        "opposite_sign_fraction": mean(direction*x < -EPS),
        "no_change_fraction": mean(np.abs(x) <= EPS),
    }


def local(x, top):
    active = x > EPS
    support = active.mean(axis=0)
    avg = x.mean(axis=0)
    rank = np.lexsort((np.arange(x.shape[1]), -support, -avg))
    return [
        {"feature": int(i), "support": float(support[i]),
         "mean_activation": float(avg[i]),
         "mean_when_firing": mean(x[active[:, i], i])}
        for i in rank[:top] if support[i] > 0
    ]


def feature_overlap(entries):
    a, b = [{d["feature"] for d in entries[l]} for l in LANGS]
    return {"intersection": sorted(a & b), "intersection_n": len(a & b),
            "union_n": len(a | b), "jaccard": len(a & b)/len(a | b) if a or b else None}


def local_region(bg, en, top, rng, draws):
    entries = {l: local(x, top) for l, x in zip(LANGS, (bg,en))}
    applies = [(x > EPS).sum(axis=1) for x in (bg, en)]
    cross = (bg > EPS) & (en > EPS)
    union = (bg > EPS) | (en > EPS)
    jaccard = np.divide(cross.sum(axis=1), union.sum(axis=1), out=np.zeros(len(bg), dtype=float), where=union.any(axis=1))
    return {"top_features": entries, "top_feature_overlap": feature_overlap(entries),
            "firing_count_mean": dict(zip(LANGS, map(mean, applies))),
            "matched_active_set_jaccard_mean": mean(jaccard),
            "cosines": paired_similarity(bg,en,rng,draws),
            "centered_cosines": paired_similarity(bg,en,rng,draws,center=True)}


def candidate_row(region, category, feature, direction, bylang, discovery, holdout):
    out = {"region":region,"category":category,"feature":int(feature),
           "target_sign":"increase" if direction > 0 else "decrease"}
    for split, j in (("discovery", discovery), ("holdout", holdout)):
        for lang in LANGS:
            p, n = bylang[lang]
            d = p[j,feature] - n[j,feature]
            values = directional(d, direction)
            values.update({"positive_fire":mean(p[j,feature] > EPS),
                           "negative_fire":mean(n[j,feature] > EPS)})
            out.update({f"{split}_{lang}_{k}":v for k,v in values.items()})
    out["holdout_means_agree"] = all(direction*out[f"holdout_{l}_signed_mean"] > EPS for l in LANGS)
    out["holdout_majority_each_language"] = all(out[f"holdout_{l}_desired_sign_fraction"] > .5 for l in LANGS)
    return out


def edit_region(region, bylang, discovery, holdout, top, rng, draws):
    delta = {l:p-n for l,(p,n) in bylang.items()}
    rownorms = {l:np.linalg.norm(x,axis=1) for l,x in delta.items()}
    selected=[]
    for direction in (1, -1):
        m = {l:(direction*delta[l][discovery]).mean(axis=0) for l in LANGS}
        s = {l:(direction*delta[l][discovery] > EPS).mean(axis=0) for l in LANGS}
        strength = np.minimum(m["bg"],m["en"])
        support = np.minimum(s["bg"],s["en"])
        idx = np.lexsort((np.arange(len(strength)), -support, -strength))
        shared = [i for i in idx if strength[i] > EPS and support[i] >= .5][:top]
        selected.extend(candidate_row(region,"shared",i,direction,bylang,discovery,holdout) for i in shared)
        for lang, other in (("bg","en"),("en","bg")):
            gap = m[lang] - m[other]
            idx = np.lexsort((np.arange(len(gap)), -s[lang], -gap))
            enriched = [i for i in idx if m[lang][i] > EPS and gap[i] > EPS and
                        s[lang][i] >= .5 and s[lang][i] - s[other][i] >= .25][:top]
            selected.extend(candidate_row(region,f"{lang}_enriched",i,direction,bylang,discovery,holdout)
                            for i in enriched)
    full_cos = paired_similarity(delta["bg"],delta["en"],rng,draws)
    centered = paired_similarity(delta["bg"],delta["en"],rng,draws,center=True)
    holdout_cos = paired_similarity(delta["bg"][holdout],delta["en"][holdout],rng,draws)
    support = {l:{"mean_positive_l0":mean((bylang[l][0] > EPS).sum(axis=1)),
                  "mean_negative_l0":mean((bylang[l][1] > EPS).sum(axis=1)),
                  "median_delta_l2":float(np.median(rownorms[l])),
                  "mean_delta_l0":mean((np.abs(delta[l]) > EPS).sum(axis=1))}
               for l in LANGS}
    positives = set(np.flatnonzero(np.any(delta["bg"] > EPS,axis=0))) & set(np.flatnonzero(np.any(delta["en"] > EPS,axis=0)))
    negatives = set(np.flatnonzero(np.any(delta["bg"] < -EPS,axis=0))) & set(np.flatnonzero(np.any(delta["en"] < -EPS,axis=0)))
    return {"support":support,"cosines":full_cos,"centered_cosines":centered,
            "holdout_cosines":holdout_cos,
            "shared_direction_seen_at_least_once":{"increase":len(positives),"decrease":len(negatives)},
            "selected_features":selected}


def get_inputs(path, data):
    archive = np.load(path,allow_pickle=False)
    def string(x):
        return x.decode() if isinstance(x,bytes) else str(x)
    keys = [(string(i),string(l)) for i,l in zip(archive["ids"],archive["langs"],strict=True)]
    ids = sorted({i for i,_ in keys})
    if len(set(keys)) != len(keys) or set(keys) != {(i,l) for i in ids for l in LANGS}:
        raise ValueError("Expected exactly one BG and EN row per case ID")
    if len(ids) < 6:
        raise ValueError("At least six bilingual pairs required")
    meta = {}
    if data:
        rows = [json.loads(v) for v in data.read_text(encoding="utf-8").splitlines() if v.strip()]
        # A bilingual corpus can be flat or nested; use it for provenance, not ordering.
        if len(rows) not in (len(ids),len(keys)):
            raise ValueError("Data row count does not match bilingual activations")
        if all("case_id" in row and "lang" in row for row in rows):
            indexed = {(str(row["case_id"]),row["lang"]):row for row in rows}
            if set(indexed) != set(keys) or len(indexed) != len(rows):
                raise ValueError("Data and activation (case, language) IDs do not agree")
            for k in ("form","unit"):
                values = np.array([indexed[i,"bg"].get(k) or "" for i in ids])
                if all(v and v == indexed[i,"en"].get(k) for i,v in zip(ids,values)):
                    meta[k] = values
    key_index = {v:i for i,v in enumerate(keys)}
    bylang = {l:[key_index[i,l] for i in ids] for l in LANGS}
    want = ["phrase_mean","phrase_max","suffix_pos","suffix_neg","last_pos","last_neg"]
    if "control_pos" in archive.files and "control_neg" in archive.files:
        want.extend(("control_pos","control_neg"))
    mats = {}
    shape = None
    for name in want:
        matrix = archive[name].astype(np.float32,copy=False)
        if shape is None:
            shape = matrix.shape
        if matrix.ndim != 2 or matrix.shape != shape or len(matrix) != len(keys) or not np.isfinite(matrix).all():
            raise ValueError(f"{name}: expected finite array of shape {shape} and {len(keys)} rows")
        if np.any(matrix < -EPS):
            raise ValueError(f"{name}: negative SAE activation")
        mats[name] = {l:matrix[ix] for l,ix in bylang.items()}
    return ids,mats,meta


def markdown(r):
    lines = ["# Bilingual duration-deletion activation analysis","",
             f"{r['n_pairs']} matched translation pairs; {len(r['discovery_ids'])} discovery / {len(r['holdout_ids'])} held out.",
             "", "## Original duration spans", "",
             "| Summary | Shared top features | Top-set Jaccard | Matched cosine | Unmatched cosine | Shuffle p |",
             "|---|---:|---:|---:|---:|---:|"]
    def fmt(x):
        return f"{x:.3f}" if x is not None else "n/a"
    def pval(x):
        return f"{x:.4f}" if x is not None else "n/a"
    for name,m in r["phrase"].items():
        o=m["top_feature_overlap"]; c=m["cosines"]
        lines.append(f"| {name} | {o['intersection_n']} | {fmt(o['jaccard'])} | "
                     f"{fmt(c.get('matched_mean'))} | {fmt(c.get('unmatched_mean'))} | {pval(c.get('shuffle_p_one_sided'))} |")
    for name,m in r["phrase"].items():
        lines.append(f"\n**{name}, top duration-span feature IDs (fraction firing)**")
        for l, f in m["top_features"].items():
            lines.append(f"- {l.upper()}: " + ", ".join(f"{e['feature']} ({e['support']:.0%})" for e in f))
    lines += ["", "## Signed downstream deltas: original minus deletion", "",
              "| Region / contrast | Matched cosine | Unmatched cosine | Difference | Shuffle p | Pairs |",
              "|---|---:|---:|---:|---:|---:|"]
    for name,m in r["edits"].items():
        for key in ("cosines","centered_cosines","holdout_cosines"):
            c=m[key]; tag=key.replace("_cosines","").replace("cosines","all")
            lines.append(f"| {name} / {tag} | {fmt(c.get('matched_mean'))} | {fmt(c.get('unmatched_mean'))} | "
                         f"{fmt(c.get('matched_minus_unmatched'))} | {pval(c.get('shuffle_p_one_sided'))} | {c['pairs']} |")
    if r["form_cosines"]:
        lines += ["", "## Number form subsets (descriptive)", "",
                  "| Region | Form | Pairs | Matched cosine | Unmatched within form |",
                  "|---|---|---:|---:|---:|"]
        for name, fs in r["form_cosines"].items():
            for form,c in fs.items():
                lines.append(f"| {name} | {form} | {c['pairs']} | {fmt(c.get('matched_mean'))} | {fmt(c.get('unmatched_mean'))} |")
    lines += ["", "## Discovery features tested on held-out cases", "",
              "Each entry below is a training-ranked shared feature. Signed means are original minus deletion. "
              "Both support fractions are the share of held-out cases changing in the discovery direction.", "",
              "| Region | Sign | Feature | BG / EN holdout means | BG / EN holdout support |",
              "|---|---|---:|---:|---:|"]
    for name,m in r["edits"].items():
        for direction in ("increase","decrease"):
            rows=[f for f in m["selected_features"] if f["category"]=="shared" and f["target_sign"]==direction]
            for f in rows[:3]:
                lines.append(f"| {name} | {direction} | {f['feature']} | "
                             f"{f['holdout_bg_signed_mean']:+.3f} / {f['holdout_en_signed_mean']:+.3f} | "
                             f"{f['holdout_bg_desired_sign_fraction']:.0%} / {f['holdout_en_desired_sign_fraction']:.0%} |")
    lines += ["", "See selected_features.csv for all shared and language-enriched discovery ranks and both splits' firing/support.",
              "", "## Interpretation", "",
              "- The duration phrase exists only in originals; phrase overlap is descriptive, not an original-versus-deletion comparison.",
              "- Deletion is a causal edit of the input, not a feature-level causal intervention. Downstream deltas can also reflect position, tokenization, or grammar.",
              "- Centered cosine subtracts each language’s average feature delta. It is an exploratory comparison, not a predictive holdout result.",
              "- Permutation tests compare translation indexing against random case mappings. P-values are exploratory and uncorrected; features are not claimed to be monosemantic.",
              "- Discovery is separate from held-out feature sign checks. Twenty synthetic pairs do not establish clinical generalization."]
    return "\n".join(lines)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path)
    p.add_argument("--activations",type=Path,required=True)
    p.add_argument("--out-dir",type=Path,required=True)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--top",type=int,default=10)
    p.add_argument("--permutations",type=int,default=4999)
    args=p.parse_args()
    if args.top < 1 or args.permutations < 1:
        p.error("--top and --permutations must be positive")
    ids,m,meta=get_inputs(args.activations,args.data)
    rng=np.random.default_rng(args.seed)
    order=rng.permutation(len(ids))
    n_test=max(3,round(.4*len(ids)))
    h=np.sort(order[:n_test]); d=np.sort(order[n_test:])
    result={"n_pairs":len(ids),"n_features":int(m["phrase_mean"]["bg"].shape[1]),"seed":args.seed,
            "discovery_ids":[ids[i] for i in d],"holdout_ids":[ids[i] for i in h],
            "phrase":{},"edits":{},"form_cosines":{}}
    for name in ("phrase_mean","phrase_max"):
        result["phrase"][name]=local_region(m[name]["bg"],m[name]["en"],args.top,rng,args.permutations)
    for name in ("suffix","last","control"):
        if f"{name}_pos" in m:
            a={l:(m[f"{name}_pos"][l],m[f"{name}_neg"][l]) for l in LANGS}
            result["edits"][name]=edit_region(name,a,d,h,args.top,rng,args.permutations)
    if "form" in meta:
        form = meta["form"]
        contrasts = {name:(m[name]["bg"],m[name]["en"]) for name in ("phrase_mean","phrase_max")}
        for name in result["edits"]:
            contrasts[name] = tuple(m[f"{name}_pos"][l]-m[f"{name}_neg"][l] for l in LANGS)
        for name,(bg,en) in contrasts.items():
            result["form_cosines"][name] = {}
            for v in np.unique(form):
                f = form == v
                c = paired_similarity(bg[f],en[f],rng,args.permutations)
                result["form_cosines"][name][str(v)] = {k:c[k] for k in
                    ("pairs","matched_mean","unmatched_mean","matched_minus_unmatched") if k in c}
    args.out_dir.mkdir(parents=True,exist_ok=True)
    (args.out_dir/"metrics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (args.out_dir/"report.md").write_text(markdown(result),encoding="utf-8")
    chosen=[f for region in result["edits"].values() for f in region["selected_features"]]
    with (args.out_dir/"selected_features.csv").open("w",encoding="utf-8",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(chosen[0]) if chosen else ["region","category","feature","target_sign"])
        writer.writeheader()
        writer.writerows(chosen)
    print(args.out_dir/"report.md")


if __name__=="__main__":
    main()
