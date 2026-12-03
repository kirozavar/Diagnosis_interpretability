"""Combine exact-deletion and position-preserved control layer profiles."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def load(path):
    with open(path,newline='') as f:
        return {(r['region'],int(r['layer'])):r for r in csv.DictReader(f)}

def main():
    a=load('results/layer_metrics.csv'); b=load('results_mask/layer_metrics.csv')
    layers=list(range(18))
    colors=['#5C3FB5','#087F80']
    fig,axes=plt.subplots(3,1,figsize=(8,8.4),sharex=True,layout='constrained')
    for ax,region,title,highlights in zip(axes,('phrase_mean','suffix','last'),
        ('A. Inside the duration phrase','B. Next four unchanged tokens','C. Last unchanged token'),
        ([3],[6,8],[])):
        sources=[(a,colors[0],'Exact deletion' if region!='phrase_mean' else 'Full note only')]
        if region!='phrase_mean': sources.append((b,colors[1],'Position-preserving mask'))
        for source,color,label in sources:
            ys=[float(source[(region,i)]['holdout_same_unit_gap']) for i in layers]
            ax.plot(layers,ys,'o-',color=color,label=label,lw=1.6,ms=4)
        for i in highlights:
            ax.axvline(i,color='#8b90a0',alpha=.4,linestyle=':')
            ax.text(i+.18,.89,f'L{i}',transform=ax.get_xaxis_transform(),fontsize=9,color='#334155')
        ax.axhline(0,color='#334155',lw=.8)
        ax.grid(axis='y',color='#d5dee9',alpha=.65)
        ax.spines[['right','top']].set_visible(False)
        ax.set_title(title,loc='left',size=11,weight='bold')
        ax.legend(loc='lower right',fontsize=8,frameon=False)
    axes[-1].set_xticks(layers)
    axes[-1].set_xlabel('Gemma decoder layer (zero-based)')
    fig.supylabel('Held-out match advantage (cosine gap)',fontsize=11)
    fig.suptitle('Duration evidence across all 18 MLP-output SAEs\nMatching translations vs different cases with the same time unit',fontsize=13,weight='bold')
    fig.savefig(Path('results')/'duration_layer_comparison.png',dpi=180,facecolor='white')

if __name__=='__main__': main()
