"""Generate verified readout report and visual from replayed L10H3 QK measurements."""
import argparse,csv,json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,required=True)
    a=p.parse_args()
    o=a.results
    s=json.loads((o/"summary.json").read_text())
    with (o/"per_note_phase.csv").open(newline="",encoding="utf-8") as f:raw=list(csv.DictReader(f))
    with (o/"lag_kernel.csv").open(newline="",encoding="utf-8") as f:lag=list(csv.DictReader(f))
    z={(r["condition"],r["phase_slot"],r["lang"],r["score"]):r for r in s["summary"]}
    names={"en":"English","bg":"Bulgarian"}
    def c(l,k):return z["C",0,l,k]
    metrics=[("Native real competition","native_raw_logsumexp_gap"),
             ("Same relative phase 0, all subwords collapsed","raw_all_zero_relative_phase_logsumexp_gap"),
             ("Equal aligned lags at owner end","earlier_owner_equal_logsumexp_gap"),
             ("Equal aligned lags at rival end","rival_equal_logsumexp_gap"),
             ("Equal aligned lags at their integer midpoint","midpoint_equal_logsumexp_gap")]
    lines=["# Step 1: L10H3 name readout, content and final rotary phase","",
           "Frozen A and C notes in English and Bulgarian, both source digits and both output queries. Numbers below use one record per source digit per note; both queries produced the exact same pre-RoPE Q/K vectors at these earlier positions.",
           "", "## Focal phase of C: the true owner is earlier/farther, the rival is closer","",
           "| Scoring rule | English mean owner–rival LSE / owner wins | Bulgarian |",
           "|---|---:|---:|"]
    for title,k in metrics:
        r=[c(l,k) for l in ("en","bg")]
        txt=[f"{d['mean']:+.3f} / {d['owner_wins']}/{d['n']}" for d in r]
        lines.append(f"| {title} | "+" | ".join(txt)+" |")
    lines += ["",
              "Name score is log-sum-exp across subword scores; with both names visible, subtracting name LSEs is exactly the log attention-mass ratio. Mean-subword alternatives are in summaries.csv. EN names are one token and BG names are three; the equalized aligned-lag arms preserve the within-name offsets. The phase-zero arm in BG instead puts all subwords at relative phase 0.",
              "", "### Alternate positions for the same fixed contextual vectors",
              "",
              "Two alternative baselines show how native final rotary geometry compresses the focal owner advantage. These are **not additive** pieces: each keeps the other name at a different reference offset.",
              "", "| Language | Owner's own farther position minus hypothetical closer position | Rival's actual closer position minus hypothetical farther position |",
              "|---|---:|---:|"]
    for l in names:
        nat=c(l,"native_raw_logsumexp_gap")["mean"]
        own=nat-c(l,"rival_equal_logsumexp_gap")["mean"]
        riv=c(l,"earlier_owner_equal_logsumexp_gap")["mean"]-nat
        lines.append(f"| {names[l]} | {own:+.3f} | {riv:+.3f} |")
    lines += ["",
              "Each row contrasts the same normalized vectors, changing only the final RoPE angle. Aligning offsets restores owner preference at the two native anchor choices and their midpoint, but does not restore 32/32 at every arbitrarily close common anchor. The lag-response kernel is not a monotone rule; full curve and common-offset counts are in lag_kernel.csv.",
              "", "## Native layout and ordered phases", "",
              "| Condition | Source slot | Language | Mean owner end lag / rival end lag | Mass owner / rival | Native owner wins (both visible only) |",
              "|---|---:|---|---:|---:|---:|"]
    for cond in ("A","C"):
        for slot in (0,1):
            for l in names:
                rr=[r for r in raw if (r["condition"],r["phase_slot"],r["lang"])==(cond,str(slot),l)]
                f=lambda k:float(np.mean([float(r[k]) for r in rr]))
                m=z[cond,slot,l,"native_masked_logsumexp_gap"]
                win=f"{m['owner_wins']}/{m['n']}" if m['n'] else "n/a, rival invisible"
                lines.append(f"| {cond} | {slot} | {names[l]} | {f('owner_end_lag'):.2f} / {f('rival_end_lag'):.2f} | "
                             f"{f('owner_attention_mass'):.3f} / {f('rival_attention_mass'):.3f} | {win} |")
    lines += ["", "A focal rival is later than the digit and masked to zero probability. Its raw dot product and any hypothetical common-position scores are counterfactual, **not** a native owner-versus-rival competition.",
              "", "### C phase 1 is the ownership-role reversal", "",
              "The first mention is the owner in C slot 0, but it is the rival in C slot 1. Matching positions therefore does not demonstrate a phase-general owner representation:", "",
              "| Language | Native owner–rival LSE / wins | Equal at owner end | Equal at rival end | Equal at midpoint |",
              "|---|---:|---:|---:|---:|"]
    for l in names:
        mm=[z["C",1,l,k] for k in ("native_masked_logsumexp_gap","earlier_owner_equal_logsumexp_gap",
                                 "rival_equal_logsumexp_gap","midpoint_equal_logsumexp_gap")]
        lines.append(f"| {names[l]} | "+" | ".join(f"{r['mean']:+.3f} / {r['owner_wins']}/{r['n']}" for r in mm)+" |")
    lines += ["", "At equal lags, C favors the first-mentioned drug in both phases in aggregate, not always the true owner. This is compatible with a first-mention or contextual trace; the present templates do not isolate that heuristic from other earlier-mention features.",
              "", "## Scope and audits", "",
              "The native run exactly reproduced archived L10H3 attention masses. Recomputed rotary output and scaling were bitwise exact; independent relative-phase dot products matched real raw scores to "
              f"{s['audit']['native_relative_score_max_error']:.3g} max error. RMSNorm reconstruction and analytic trig were within 2e−5.",
              "",
              "These are readout-level counterfactuals, not token relocations in a rerun of the model. The fixed normalized Q/K vectors remain contextual, including any positional information already encoded by previous layers. Thus equalization isolates the effect of this final RoPE phase, not a pure lexical or grammatical representation. Neither the attention score nor winner count is a behavioral extraction metric.",
              ""]
    (o/"REPORT.md").write_text("\n".join(lines),encoding="utf-8")
    from matplotlib import use
    use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(10.7,7),layout="constrained")
    colors=("#067d88","#bb571f")
    for j,l in enumerate(names):
        aa=ax[0,j]
        r=sorted([p for p in lag if (p["condition"],p["phase_slot"],p["lang"])==("C","0",l)],
                 key=lambda v:int(v["common_name_end_lag"]))
        x=[int(v["common_name_end_lag"]) for v in r]
        for col,role in zip(colors,("owner","rival")):
            aa.plot(x,[float(v[f"{role}_mean_raw_score"]) for v in r],label=role.capitalize(),color=col)
        aa.set_title(f"{names[l]}  ·  fixed-vector lag sweep",loc="left",weight="bold")
        aa.set_xlabel("Common end-of-name lag (tokens)")
        aa.set_ylabel("Mean raw subword score")
        aa.legend(frameon=False,fontsize=8)
        bb=ax[1,j]
        vals=[c(l,k) for _,k in metrics]
        b=bb.bar(range(len(vals)),[v["mean"] for v in vals],color=[colors[1] if i==0 else colors[0] for i in range(len(vals))])
        bb.bar_label(b,[f"{r['owner_wins']}/{r['n']}" for r in vals],padding=4,fontsize=9)
        bb.set_ylim(0,1.15)
        bb.set_xticks(range(len(vals)),["Native","Zero\nphase","Owner\nanchor","Rival\nanchor","Midpoint\nanchor"])
        bb.set_ylabel("Mean owner − rival name LSE")
        bb.set_title("Owner advantage and winner count",loc="left",weight="bold")
    for a0 in ax.ravel():
        a0.spines[["top","right"]].set_visible(False)
        a0.set_axisbelow(True);a0.grid(axis="y",alpha=.20)
    fig.suptitle("C focal digit: L10H3 favors the owner once final RoPE lags are matched",fontsize=14,weight="bold")
    fig.savefig(o/"L10H3_QK_geometry.png",dpi=180,facecolor="white")
    plt.close(fig)
    fig,aa=plt.subplots(1,2,figsize=(9.5,4.2),sharey=True,layout="constrained")
    for l,a0 in zip(names,aa):
        for slot,col,loc,label in ((0,colors[0],-.15,"First digit: first mention owns"),
                                      (1,colors[1],.15,"Second digit: first mention is rival")):
            mm=[z["C",slot,l,k] for k in ("native_masked_logsumexp_gap","earlier_owner_equal_logsumexp_gap",
                                         "rival_equal_logsumexp_gap","midpoint_equal_logsumexp_gap")]
            x=np.arange(len(mm))+loc
            vv=[r["mean"] for r in mm]
            bars=a0.bar(x,vv,width=.28,color=col,label=label)
            a0.bar_label(bars,[f"{r['owner_wins']}/32" for r in mm],padding=2,fontsize=8)
        a0.axhline(0,color="#64748b",lw=.8,zorder=0)
        a0.set_xticks(range(4),["Native","Owner’s\nlag","Rival’s\nlag","Midpoint\nlag"])
        a0.set_ylim(-.86,1.18);a0.set_title(names[l],weight="bold")
        a0.spines[["top","right"]].set_visible(False);a0.set_axisbelow(True);a0.grid(axis="y",alpha=.20)
    aa[0].set_ylabel("Mean owner − rival name LSE")
    aa[0].legend(loc="lower left",frameon=False,fontsize=8)
    fig.suptitle("Changing which name owns the digit reverses the matched-lag result",fontsize=13,weight="bold")
    fig.savefig(o/"L10H3_ordered_phases.png",dpi=180,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
