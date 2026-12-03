"""Replot the original head sufficiency experiment at the per-case level."""
import argparse
import csv
import io
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with zipfile.ZipFile(a.archive) as z:
        def table(name):
            return list(csv.DictReader(io.StringIO(z.read(name).decode())))
        singles=[dict(condition=f"L{r['layer']}H{r['heads']}",case_id=r["case_id"],
                      recipient_amount=int(r["receiver_amount"]),donor_amount=int(r["donor_amount"]),
                      donor_margin_shift=float(r["donor_contrast_shift"]),flipped=(r["flipped"]=="True"))
                 for r in table("sufficiency/trial_results.csv") if "+" not in r["heads"]]
        joint=[dict(condition="L11H2 + L12H1",case_id=r["case_id"],
                    recipient_amount=int(r["recipient_amount"]),donor_amount=int(r["donor_amount"]),
                    donor_margin_shift=float(r["donor_contrast_shift"]),flipped=(r["flipped"]=="True"))
               for r in table("joint/trial_results.csv") if r["condition"]=="L11H2_L12H1"]
    bins=[f"L{layer}H{head}" for layer in (11,12) for head in range(4)]+["L11H2 + L12H1"]
    rows=singles+joint
    cases=sorted(set(r["case_id"] for r in rows))
    for label in bins:
        for i,j in ((4,7),(7,4)):
            actual=[r["case_id"] for r in rows if r["condition"]==label and r["recipient_amount"]==i and r["donor_amount"]==j]
            assert sorted(actual)==cases
    assert len(cases)==8 and len(rows)==144
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/"panel_B_data.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    fig,ax=plt.subplots(figsize=(11.2,5.25))
    fig.subplots_adjust(left=.085,right=.97,top=.81,bottom=.23)
    colors={4:"#00727B",7:"#BD531B"}
    offsets={4:-.19,7:.19}
    markers={4:"o",7:"^"}
    scales={case:j for case,j in zip(cases,np.linspace(-.11,.11,len(cases)))}
    for i,c in enumerate(bins):
        for amount in (4,7):
            subset=[r for r in rows if r["condition"]==c and r["recipient_amount"]==amount]
            x=np.array([i+offsets[amount]+scales[r["case_id"]] for r in subset])
            y=np.array([r["donor_margin_shift"] for r in subset])
            ax.scatter(x,y,c=colors[amount],s=32,marker=markers[amount],edgecolor="white",linewidth=.4,zorder=3)
            center=i+offsets[amount]
            ax.hlines(np.median(y),center-.12,center+.12,color="#212A36",linewidth=1.35,zorder=4)
        n=sum(r["flipped"] for r in rows if r["condition"]==c)
        ax.text(i,.98,f"{n}/16",transform=ax.get_xaxis_transform(),ha="center",va="top",fontsize=9,color="#283749")
    ax.axhline(0,color="#64748b",lw=.8,zorder=0)
    ax.axvline(7.5,color="#cbd5e1",lw=.9,zorder=0)
    ax.set_xticks(range(len(bins)),[s.replace(" + "," +\n") for s in bins])
    ax.set_xlim(-.48,len(bins)-.52)
    ax.set_ylim(min(-1.35,min(r["donor_margin_shift"] for r in rows)-.15),
                max(r["donor_margin_shift"] for r in rows)+1.55)
    ax.set_ylabel("Shift toward donor digit (logits)")
    ax.set_xlabel("Answer-position head output transplanted (zero-based)")
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.23);ax.set_axisbelow(True)
    fig.text(.085,.952,"B  |  What each head writes at the answer position",fontsize=17,weight="bold",color="#212A36")
    fig.text(.085,.895,"Eight original English contexts, two reciprocal donor swaps per context",fontsize=11,color="#40566c")
    handles=[Line2D([0],[0],marker=markers[k],color="none",markerfacecolor=colors[k],markeredgecolor="none",
                    label=f"{k} recipient ← {11-k} donor",markersize=7) for k in (4,7)]
    handles.append(Line2D([0],[0],color="#212A36",lw=1.4,label="Direction median"))
    ax.legend(handles=handles,loc="upper left",bbox_to_anchor=(0,1.08),ncol=3,frameon=False,borderaxespad=0,fontsize=9)
    fig.text(.085,.055,"Each point is one direction of one paired context. Counts above are donor-preference flips out of 16 reciprocal comparisons.",
             fontsize=9,color="#526779")
    fig.savefig(a.out/"panel_B_per_pair.png",dpi=200,facecolor="white")
    fig.savefig(a.out/"panel_B_per_pair.svg",facecolor="white")


if __name__=="__main__":
    main()
