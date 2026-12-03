"""Show which head-output interventions actually crossed the pairwise boundary."""
import argparse
import csv
import io
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with zipfile.ZipFile(a.archive) as z:
        rows=[{
            "case_id":r["case_id"],"recipient_amount":int(r["receiver_amount"]),
            "donor_amount":int(r["donor_amount"]),
            "clean_donor_minus_recipient":float(r["clean_donor_minus_recipient"]),
            "patched_donor_minus_recipient":float(r["patched_donor_minus_recipient"]),
            "flipped":r["flipped"]=="True",
        } for r in csv.DictReader(io.StringIO(z.read("sufficiency/trial_results.csv").decode()))
          if r["layer"]=="11" and r["heads"]=="2"]
    assert len(rows)==16 and sum(r["flipped"] for r in rows)==12
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/"L11H2_threshold_data.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    fig,axes=plt.subplots(1,2,figsize=(10,5.25),sharey=True)
    fig.subplots_adjust(left=.085,right=.97,top=.75,bottom=.18,wspace=.10)
    for recipient,ax,color,marker in zip((4,7),axes,("#00727B","#BD531B"),("o","^")):
        subset=sorted((r for r in rows if r["recipient_amount"]==recipient),key=lambda r:r["case_id"])
        assert len(subset)==8
        for i,r in enumerate(subset):
            y=r["clean_donor_minus_recipient"]; p=r["patched_donor_minus_recipient"]
            assert (p>0)==r["flipped"] and y<0
            ax.plot([i,i],[y,p],color=color,lw=1.6,alpha=.72 if r["flipped"] else .47)
            ax.scatter(i,y,s=49,marker=marker,facecolor="white",edgecolor=color,linewidth=1.2,zorder=3)
            ax.scatter(i,p,s=49,marker=marker,facecolor=color,edgecolor="white",linewidth=.4,zorder=4)
            if not r["flipped"]:
                ax.annotate(f"{p:+.2f}",(i,p),xytext=(0,-13),textcoords="offset points",ha="center",fontsize=8,
                            color="#3F4B59")
        ax.axhline(0,color="#202a36",lw=1,ls="--",zorder=0)
        ax.set_xticks(range(len(subset)),[r["case_id"].split("-")[-1] for r in subset])
        ax.set_xlim(-.48,7.48)
        ax.set_title(f"{recipient} recipient ← {11-recipient} donor   ·   {sum(r['flipped'] for r in subset)}/8 flipped",loc="left",fontsize=11)
        ax.set_xlabel("Original case ID")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.20)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Donor minus recipient logit")
    fig.text(.085,.948,"B detail  |  Where the L11H2 swaps crossed zero",fontsize=17,weight="bold",color="#212A36")
    fig.text(.085,.89,"Head output alone, at the answer position",fontsize=11,color="#40566c")
    handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor="white",markeredgecolor="#2A3948",label="Clean"),
             Line2D([0],[0],marker="o",color="none",markerfacecolor="#2A3948",markeredgecolor="none",label="Patched"),
             Line2D([0],[0],color="#202a36",ls="--",label="Preference threshold")]
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.075,.858),ncol=3,frameon=False,fontsize=9)
    fig.text(.085,.058,"Above zero the donor digit wins the forced 4/7 comparison. Labels show the four patched margins that stayed below zero.",
             color="#526779",fontsize=9)
    fig.savefig(a.out/"L11H2_threshold.png",dpi=200,facecolor="white")
    fig.savefig(a.out/"L11H2_threshold.svg",facecolor="white")
    print([(a,sum(r["flipped"] for r in rows if r["recipient_amount"]==a)) for a in (4,7)])
    print([(r["case_id"],r["recipient_amount"],round(r["patched_donor_minus_recipient"],3)) for r in rows if not r["flipped"]])


if __name__=="__main__":
    main()
