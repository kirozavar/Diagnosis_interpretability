"""Show the improvement in reading versus the unrecovered exact answers."""
import argparse,csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('results',type=Path);p.add_argument('figure',type=Path);a=p.parse_args()
s=json.loads((a.results/'summary.json').read_text())['summary']
r=list(csv.DictReader((a.results/'per_prompt.csv').open()))
fig,axs=plt.subplots(1,3,figsize=(11.8,4.35),layout='constrained')
arms=['clean','rival_edge','rival_value','nearby_edge'];x=np.arange(4);names=['Clean','Block\nrival edge','Remove\nrival write','Nearby\ncontrol']
for j,lang in enumerate(('en','bg')):
 c=['#207881','#b96436'][j]; p=x+.32*(j-.5)
 y=[s[lang][k]['both_ranks'] for k in arms]
 axs[0].bar(p,y,width=.29,color=c,label=['English','Bulgarian'][j])
 for z,t in zip(p,y):axs[0].text(z,t+.12,str(t),ha='center',va='bottom',fontsize=8)
 y=[np.mean([float(t['answer_logit_margin']) for t in r if t['lang']==lang and t['slot']=='1' and t['mode']==k]) for k in arms]
 axs[1].bar(p,y,width=.29,color=c)
 for z,t in zip(p,y):axs[1].text(z,t-.012,f'{t:.2f}',ha='center',va='top',fontsize=8)
 y=[s[lang][k]['both_greedy_exact'] for k in arms]
 axs[2].bar(p,y,width=.29,color=c)
 for z,t in zip(p,y):axs[2].text(z,t+.35,str(t),ha='center',va='bottom',color=c,fontsize=9)
for ax in axs:
 ax.set_xticks(x,names,fontsize=8);ax.spines[['top','right']].set_visible(False)
 ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
axs[0].set(title='A. L11H2 ranks',ylabel='Notes with both ranks right / 32',ylim=(0,8))
axs[1].set(title='B. Second drug’s final margin',ylabel='Mean correct minus rival logit',ylim=(-1.05,0))
axs[2].set(title='C. Actual greedy answers',ylabel='Notes with both answers right / 32',ylim=(0,32))
axs[0].legend(frameon=False,loc='upper left',fontsize=8)
fig.suptitle('Removing the rival improves reading, not extraction',fontsize=15,fontweight='bold')
fig.savefig(a.figure,dpi=180,bbox_inches='tight',pad_inches=.15,facecolor='white')
