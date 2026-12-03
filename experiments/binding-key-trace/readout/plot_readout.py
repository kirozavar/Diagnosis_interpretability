"""Readable visualization of frozen-scale direct logit terms."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
p=argparse.ArgumentParser();p.add_argument('summary',type=Path);p.add_argument('image',type=Path)
a=p.parse_args()
r=json.loads(a.summary.read_text())
heads=['L11H2','L11H3','L12H1']
fig, axes=plt.subplots(1,2,figsize=(11,4.4),sharey=True)
colors=['#2a756e','#b46d32','#8090aa']
for ax,slot,title in zip(axes,['first target','second target'],['A. Requested drug listed first','B. Requested drug listed second']):
    ax.axvline(0,color='#586571',lw=.8,zorder=1)
    for i,head in enumerate(heads):
        v=[r[slot][head+k] for k in ('_target','_rival','_non_digit')]
        pos=neg=0
        for j,(value,col) in enumerate(zip(v,colors)):
            left=pos if value>=0 else neg
            ax.barh(i,value,left=left,color=col,height=.5,label=['Requested digit','Distractor digit','Other tokens'][j] if i==0 else None)
            if value>=0: pos+=value
            else: neg+=value
        ax.scatter(sum(v),i,marker='D',color='#202b3d',s=30,zorder=5,label='Total head write' if i==0 else None)
    ax.barh(3,r[slot]['L15_colon'],height=.5,color='#574c8a',label='Colon edge (all L15 heads)')
    ax.set_yticks(range(4),[*heads,'L15 colon → answer'])
    ax.set(xlabel='Contribution to requested-minus-rival logit margin',title=title)
    ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    for side in ('top','right'): ax.spines[side].set_visible(False)
lims=[ax.get_xlim() for ax in axes]
lim=max(abs(x) for pair in lims for x in pair)
for ax in axes: ax.set_xlim(-lim,lim)
# Put listed heads at the top.
axes[0].set_ylim(3.55,-.55)
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,ncol=3,loc='lower center',bbox_to_anchor=(.5,.015),frameon=False)
fig.suptitle('What each head writes toward the requested digit',fontsize=15,fontweight='bold',y=.99)
fig.subplots_adjust(left=.18,right=.975,bottom=.25,top=.81,wspace=.25)
fig.savefig(a.image,dpi=180,facecolor='white',bbox_inches='tight',pad_inches=.18)
