"""Render the two-drug intervention summary from the measured next-token results."""
from pathlib import Path
import argparse, csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def render(results, out):
    with (results/'per_prompt.csv').open() as f:
        rows=list(csv.DictReader(f))
    modes={
        'clean':'Clean',
        'L12H1_block_rival':'L12H1: block rival (oracle)',
        'L12H1_block_both':'L12H1: block both digits',
        'L12H1_block_first':'L12H1: block first digit',
        'L12H1_swap_query':'L12H1: swap query output',
        'L11H2_swap_query':'L11H2: swap query output',
        'L11H3_block_target':'L11H3: block target (oracle)',
    }
    modes={k:v for k,v in modes.items() if any(r['condition']==k for r in rows)}
    plt.rcParams.update({'font.size':10,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False})
    fig,(a,b)=plt.subplots(1,2,figsize=(11.6,5.2),gridspec_kw={'width_ratios':[1.28,1]})
    for j,(k,label) in enumerate(modes.items()):
        r=[x for x in rows if x['condition']==k]
        bynote={n:sum(x['top_correct']=='True' for x in r if x['note_id']==n) for n in {x['note_id'] for x in r}}
        hits=sum(v==2 for v in bynote.values())
        a.barh(j,hits,color=('#a66328' if 'oracle' in label else '#233d59' if j==0 else '#306f82'),height=.55)
        a.text(hits+.35,j,f'{hits}/32',va='center',color='#233d59',fontweight='bold')
        for s,col in [(0,'#2d6d9c'),(1,'#a95727')]:
            data=np.array([float(x['delta_margin']) for x in r if int(x['target_slot'])==s])
            off=.17*(2*s-1)
            jitter=np.random.default_rng(s).uniform(-.07,.07,len(data))
            b.scatter(data,j+off+jitter,s=11,alpha=.37,color=col,label=('First drug' if s==0 else 'Second drug') if j==0 else None)
            b.scatter([data.mean()],[j+off],s=42,marker='D',edgecolors='white',linewidths=.6,color=col,zorder=3)
    a.set_yticks(range(len(modes)),list(modes.values()))
    a.set(xlim=(0,32),xlabel='Notes with both next-token answers correct',title='A. Two-drug accuracy')
    b.set_yticks(range(len(modes)),[])
    b.set(xlabel='Change in requested-digit margin (logits)',title='B. Prompt-level effects by requested slot')
    b.axvline(0,color='.55',lw=.8,zorder=0)
    for ax in (a,b):
        ax.invert_yaxis(); ax.set_ylim(len(modes)-.55,-.55); ax.grid(axis='x',alpha=.15); ax.set_axisbelow(True)
    b.legend(loc='lower right',bbox_to_anchor=(1,-.28),ncol=2,frameon=False)
    fig.suptitle('Gemma 3 270M: does the head determine which drug is read?',fontsize=15,fontweight='bold',y=.99)
    fig.subplots_adjust(left=.235,right=.975,bottom=.21,wspace=.31,top=.81)
    fig.savefig(out,dpi=185,facecolor='white',bbox_inches='tight',pad_inches=.18)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('results',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();render(a.results,a.out)
