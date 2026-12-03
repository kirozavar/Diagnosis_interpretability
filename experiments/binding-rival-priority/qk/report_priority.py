"""Summarize factual and final-phase counterfactual L10H3 role ranking."""
import argparse,csv,json
from pathlib import Path
import numpy as np


def read(path):
    with path.open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f))


def replay_audit(rows,archive,prior):
    if not archive or not prior:return None
    f={(r["note_id"],r["lang"]):json.loads(r["name_scores"]) for r in read(archive) if r["slot"]=="0"}
    a={(r["note_id"],int(r["slot"])):r for r in read(prior) if r["condition"]=="A"}
    errors=[]
    for r in rows:
        if r["mode"]!="native_raw":continue
        roles=[v for v in ("owner","first_rival","nearest_unqueried") if r[v+"_drug"]]
        local=[float(r[v+"_attention_mass"]) for v in roles]
        if r["phase_slot"]=="0":
            archived=f[r["note_id"],r["lang"]]
            expected=[float(archived[r[v+"_drug"]]) for v in roles]
        else:
            assert r["condition"]=="A"
            archived=a[r["note_id"],1]
            expected=[float(archived[v]) for v in ("owner_mass","distractor_mass")]
        errors.extend(abs(x-y) for x,y in zip(local,expected,strict=True))
    assert max(errors)<5e-6,max(errors)
    return dict(n_compared=len(errors),max_error=max(errors),bitwise_zero=max(errors)==0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--archive-attention",type=Path)
    p.add_argument("--baseline-attention",type=Path)
    a=p.parse_args()
    o=a.results;s=json.loads((o/"summary.json").read_text())
    rows=read(o/"per_note_phase_mode.csv")
    audit=replay_audit(rows,a.archive_attention,a.baseline_attention)
    if audit:(o/"archive_replay.json").write_text(json.dumps(audit,indent=2)+"\n")
    lookup={(r["condition"],r["phase_slot"],r["lang"],r["mode"]):r for r in s["summary"]}
    names={"en":"English","bg":"Bulgarian"}
    role_names=("owner","first_rival","nearest_unqueried")
    levels=[("Native causal scores","native_visible"),("Native raw before masking","native_raw"),
            ("Equal at owner's native lag","equal_owner_end"),("Equal at first rival's lag","equal_first_rival_end"),
            ("Equal at closest unqueried's lag","equal_nearest_unqueried_end"),("Equal at visible-name midpoint","equal_midpoint_visible"),
            ("Equal at common lag 12","equal_common_12"),("Equal at common lag 20","equal_common_20")]
    def fmt(x):return f"{x:+.3f}" if x is not None else "n/a"
    lines=["# L10H3: true owner, first rival, and nearby unqueried name","",
           f"Replayed {s['n_query_prompts']} query prompts for {s['n_unique_notes']} notes, with one result per source phase. Opposite-query Q/K and raw scores before the answer query were exactly equal, so counts below do not duplicate them.",
           "C′ (P) has an earlier rival and later true owner before the focal digit; the unqueried name is still in the future. C″ (Q) moves the unqueried name to the nearest visible mention. A first digit has a future-masked rival, while its factual second digit sees both names.", "",
           "The exact attention-mass contrast is the difference of the two names’ log-sum-exp (LSE) subword logits when both are visible. All name spans within a language have identical token counts here; per-token mean and log-mean-exp are also retained. Equal lag preserves subword spacing and changes only final RoPE phase of the observed contextual Q/K, not the underlying tokens or places where these vectors were computed.", "",
           "## C′ and C″ focal digit", "",
           "| Condition | Language | Readout | Owner−first rival LSE | Owner−unqueried LSE | Winners (owner / first / unqueried) |",
           "|---|---|---|---:|---:|---:|"]
    for cond in ("P","Q"):
        for l in names:
            for title,mode in levels:
                q=lookup.get((cond,0,l,mode))
                if q is None:continue
                native=mode=="native_visible"
                w=" / ".join(str(q[f"{tag}_wins_lse"]) if tag!="nearest_unqueried" or cond!="P" or not native else "masked"
                             for tag in role_names)
                desc=(" (hypothetical third)" if cond=="P" and not native else "")
                lines.append(f"| {'C′' if cond=='P' else 'C″'} | {names[l]} | {title}{desc} | "
                             f"{fmt(q['mean_owner_minus_first_rival_lse'])} | {fmt(q['mean_owner_minus_nearest_unqueried_lse'])} | {w} |")
    lines += ["", "### C″ counterfactual movement of one name at a time","",
              "The native and equal-lag pair contrasts identify anchor-specific changes, not a unique additive content/proximity percentage.",
              "", "| Language | Move only owner to nearest unqueried lag: Δ owner−unqueried | Move only unqueried to owner lag: Δ owner−unqueried |",
              "|---|---:|---:|"]
    for l in names:
        z=lambda m:lookup["Q",0,l,m]["mean_owner_minus_nearest_unqueried_lse"]
        nat=z("native_visible")
        lines.append(f"| {names[l]} | {z('equal_nearest_unqueried_end')-nat:+.3f} | {z('equal_owner_end')-nat:+.3f} |")
    lines += ["", "C″'s nearest unqueried mention often wins natively, but loses to the owner on average and never ranks first at the owner lag, first-rival lag, nearest lag, or midpoint after all three share that anchor. Matching at the nearest lag can still let the **owner**, not the earlier rival, win often. Owners and earlier rivals therefore should not be folded into one comparison.",
              "",
              "## A control: factual second digit versus the first drug",
              "", "| Language | Readout | Owner−earlier-rival signed LSE | Owner wins |",
              "|---|---|---:|---:|"]
    for l in names:
        for title,mode in levels:
            if mode not in ("native_visible","equal_owner_end","equal_first_rival_end","equal_midpoint_visible"):continue
            q=lookup["A",1,l,mode]
            lines.append(f"| {names[l]} | {title} | {fmt(q['mean_owner_minus_first_rival_lse'])} | {q['owner_wins_lse']}/{q['n_notes']} |")
    lines += ["", "At A's first digit, the rival receives zero native attention. Its hypothetical common-offset contrast does not measure native selection. At A's second digit, the owner (second drug) and earlier rival are visible in every note, so the positive equal-lag contrast is a legitimate factual-role control, with the move still an offline phase calculation.",
              "", "## Numerical audit and interpretation", "",
              f"Manual relative scores reproduce ONNX raw scores to {s['max_audit_residuals']['relative_raw_score_error']:.3g} max absolute error. Rotary and score scaling reconstruct bitwise. RMS normalization and independent trigonometric phase checks are within 4e−5."]
    if audit:lines += [f"Native replay matches {audit['n_compared']} archived name attention masses with max absolute error {audit['max_error']:.3g}."]
    lines += ["", "This factors the **final rotary geometry** out of the selected head’s scoring, not all positional/contextual information from the preceding model. A positive or winning attention score is not downstream value transport or successful duration extraction.",""]
    (o/"REPORT.md").write_text("\n".join(lines),encoding="utf-8")

    from matplotlib import use
    use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(10.6,6.7),layout="constrained")
    picks=[("Native","native_visible"),("Equal: owner","equal_owner_end"),
           ("Equal: first","equal_first_rival_end"),("Equal: nearest","equal_nearest_unqueried_end"),
           ("Equal: midpoint","equal_midpoint_visible")]
    colors=("#067d88","#76549b","#bc5b24")
    for j,l in enumerate(names):
        q=[lookup["Q",0,l,mode] for _,mode in picks]
        x=np.arange(len(q));up=np.zeros(len(q))
        for tag,color,title in zip(role_names,colors,("Owner","First rival","Nearest unqueried")):
            v=np.array([r[f"{tag}_wins_lse"] for r in q]); bars=ax[0,j].bar(x,v,bottom=up,color=color,label=title)
            ax[0,j].bar_label(bars,[str(k) if k else "" for k in v],label_type="center",color="white",fontsize=9)
            up+=v
        aa=ax[0,j];aa.set_ylim(0,34)
        aa.set_ylabel("Top-ranked name, of 32 notes")
        aa.set_title(names[l],weight="bold",loc="left")
        bb=ax[1,j]
        for tag,color,label,style in (("first_rival",colors[1],"Owner − first rival","-o"),("nearest_unqueried",colors[2],"Owner − nearest unqueried","-D")):
            bb.plot(x,[r[f"mean_owner_minus_{tag}_lse"] for r in q],style,color=color,label=label)
        bb.axhline(0,color="#64748b",lw=.8);bb.set_ylim(-.54,.94);bb.set_ylabel("Mean signed name-score gap")
        if j==0:
            aa.legend(frameon=False,loc="upper center",bbox_to_anchor=(.50,1.22),ncol=3,fontsize=8)
            bb.legend(frameon=False,loc="upper left",fontsize=8)
        for a0 in (aa,bb):
            a0.spines[["top","right"]].set_visible(False)
            a0.set_xticks(x,[label for label,_ in picks],rotation=20,ha="right")
            a0.grid(axis="y",alpha=.22);a0.set_axisbelow(True)
    fig.suptitle("C″: matching final RoPE lags removes the nearest-name lead",weight="bold",fontsize=14)
    fig.savefig(o/"priority_Q_name_geometry.png",dpi=180,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
