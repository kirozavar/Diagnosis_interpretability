"""Visualize name-write readback matrices and exact downstream key contrast."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('summary',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
r=json.loads(a.summary.read_text())['conditions']
fig,axes=plt.subplots(2,3,figsize=(11.7,6.6),layout='constrained',gridspec_kw={'width_ratios':[1,1,1.65]})
mx=max(abs(v) for x in r.values() for g in x.values() for u in g['role_matrix_10pct_fixed_query'] for v in u)
bars=[g['first_key_swap'][m] for x in r.values() for g in x.values() for m in ['clean','remove_rival','remove_owner','remove_names','only_names_no_other']]
for ii,(l,label) in enumerate([('en','English'),('bg','Bulgarian')]):
    for jj,(c,name) in enumerate([('A','A: simple'),('C','C: rival present')]):
        q=r[l][c];m=np.array(q['role_matrix_10pct_fixed_query'])
        ax=axes[ii,jj];im=ax.imshow(m,cmap='RdBu',vmin=-mx,vmax=mx)
        for i in range(2):
            for j in range(2): ax.text(j,i,f'{m[i,j]:+.2f}',ha='center',va='center',color='white' if abs(m[i,j])/mx>.52 else '#192a3b')
        ax.set_xticks([0,1],['Owner','Rival']);ax.set_yticks([0,1],['Owner','Rival'])
        ax.set(xlabel='Drug queried at answer',ylabel='Name value inserted' if jj==0 else '')
        ax.set_title(label+' · '+name,loc='left',fontweight='bold',fontsize=10)
    ax=axes[ii,2]
    arms=['clean','remove_rival','remove_owner','remove_names','only_names_no_other']
    labels=['Clean','Drop rival','Drop owner','Drop both','Names only']
    y=np.arange(len(arms))
    for j,c in enumerate(('A','C')):
      vv=[r[l][c]['first_key_swap'][m] for m in arms]
      ax.barh(y+.18*(2*j-1),vv,height=.31,color=['#297a81','#a05029'][j],label=c)
    ax.axvline(0,color='.45',lw=.8);ax.set_yticks(y,labels);ax.invert_yaxis()
    ax.set_xlabel('Fixed-query first-key swap score')
    ax.set_title(label+' · causal write changes',loc='left',fontweight='bold',fontsize=10)
    ax.set_xlim(min(bars)-.04,max(bars)+.04)
    if ii==0:ax.legend(frameon=False,loc='upper left',ncol=2)
    for sp in ('top','right'):ax.spines[sp].set_visible(False)
    ax.grid(axis='x',alpha=.16);ax.set_axisbelow(True)
fig.suptitle('L10H3 values write into the digit key read by L11H2',fontsize=15,fontweight='bold')
fig.savefig(a.out,dpi=180,facecolor='white',bbox_inches='tight',pad_inches=.16)
