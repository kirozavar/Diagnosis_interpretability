"""Mechanism summary; both panels use the reciprocal next-digit logit margin."""
import json,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':'#233044','axes.edgecolor':'#cbd5e1','axes.titleweight':'bold','xtick.color':'#34465a','ytick.color':'#34465a'})
root=Path(sys.argv[1]); dest=Path(sys.argv[2])
fact=json.loads((root/'results/summary.json').read_text())
raw=json.loads((root/'exact_holdout/summary.json').read_text())
ex=raw['results']
groups=['en_A','bg_A','en_C','bg_C']; labels=['EN · baseline','BG · baseline','EN · competitor','BG · competitor']
color=['#2563eb','#d97706','#0f766e','#72569d']
fig,axs=plt.subplots(1,2,figsize=(11.8,5.25),sharey=True)
fig.patch.set_facecolor('#f8fafc')
def prep(ax,title):
    ax.set_facecolor('#ffffff');ax.set_title(title,loc='left',pad=12,color='#13283c')
    ax.axvline(0,color='#94a3b8',lw=.8,zorder=1);ax.grid(axis='x',alpha=.18,zorder=0)
    ax.set_axisbelow(True);ax.set_yticks(range(4),labels);ax.set_ylim(3.55,-.55)
    ax.set_xlabel('Mean signed shift toward the swapped query (logits)')
def grouped(ax,series):
    width=min(.17,.64/len(series))
    for j,(lab,y,c) in enumerate(series):
        yy=np.arange(4)+(j-(len(series)-1)/2)*(width+.018)
        ax.barh(yy,y,height=width,color=c,label=lab,zorder=3)
    ax.legend(loc='lower left',bbox_to_anchor=(0,-.52),frameon=False,labelcolor='#233044',fontsize=9)
a,b=axs
prep(a,'A  |  Query signal depends on the digit keys')
grouped(a,[
('Full query swap',[fact[g]['margin']['clean_total'] for g in groups], '#a6b1c0'),
('Swap L11H2 query only',[fact[g]['margin']['q_sensitive_clean_keys'] for g in groups],color[0]),
('Same swap after removing L10H3 owner writes from keys',[fact[g]['margin']['q_sensitive_cut_keys'] for g in groups],color[1])])
prep(b,'B  |  Finite patches on held-out frames')
to_use=['L11H2_answer']
for spec in raw['controls']:
    if spec['name'].startswith('top_edge_1_') or spec['name'].startswith('novel_head_L9H2'):
        to_use.append(spec['name'])
def human(key):
    if key=='L11H2_answer':return 'L11H2 output at answer'
    if 'top_edge' in key:
        raw=key.split('_',3)[-1];return raw.replace('_to_',' → ').replace('_at_answer_space',' at answer').replace('.q',' Q')
    return 'L9H2 output at answer' if 'L9H2' in key else key
grouped(b,[(human(k),[ex[g][k]['swap_toward_donor'] for g in groups],color[j]) for j,k in enumerate(to_use)])
for ax in axs:ax.set_xlim(-.18,1.14)
fig.suptitle('Drug-duration binding under same-note query swaps',x=.12,y=.970,ha='left',fontsize=18,fontweight='bold',color='#13283c')
fig.text(.120,.907,'Gemma 3 270M  |  Synthetic English and Bulgarian notes  |  Forced next-digit margin, not greedy accuracy',color='#486176',fontsize=10)
fig.subplots_adjust(left=.12,right=.977,top=.81,bottom=.32,wspace=.115)
fig.savefig(dest,dpi=180,facecolor=fig.get_facecolor())
