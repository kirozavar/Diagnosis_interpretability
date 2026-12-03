"""Show which of the three name roles receives focal L10H3 attention."""
import argparse,csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('results',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
s=json.loads((a.results/'summary.json').read_text())
raw=list(csv.DictReader((a.results/'factorial_per_prompt.csv').open()))
fig,axs=plt.subplots(1,2,figsize=(11.4,4.7),sharey=True)
colors=['#2f7a72','#b46335','#65668f']
labels=['Correct owner','Queried rival','Unqueried name']
cells=['A\nOwner first\nOwner nearest','C\nOwner first\nRival nearest','C′\nRival first\nOwner nearest','C″\nRival first\nThird drug nearest']
for ax,lang,title in zip(axs,('en','bg'),('English','Bulgarian')):
    for j,key in enumerate('ACPQ'):
        rr=[r for r in raw if r['lang']==lang and r['condition']==key and r['slot']=='0']
        for k,m in enumerate(['owner_mass','rival_mass','third_mass']):
            x=j+.23*(k-1)
            yy=[float(r[m]) for r in rr]
            ax.bar(x,np.mean(yy),width=.21,alpha=.86,color=colors[k],label=labels[k] if j==0 else None)
            for i,v in enumerate(yy):
                if v>0:ax.scatter(x+.12*((i%4-1.5)/4),v,color=colors[k],s=7,alpha=.3)
        ax.text(j,.98,f'{s[lang][key]["owner_wins"]}/32 owner wins',transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=8,color='#233548')
    ax.set_xticks(range(4),cells,fontsize=8)
    ax.set_title(title,loc='left',fontweight='bold')
    ax.set_ylim(0,max(float(r[k]) for r in raw for k in ('owner_mass','rival_mass','third_mass'))*1.17)
    ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True)
    for k in ('top','right'):ax.spines[k].set_visible(False)
axs[0].set_ylabel('Focal L10H3 attention mass')
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.015),ncol=3,frameon=False)
fig.suptitle('First-name versus nearest-name controls',fontweight='bold',fontsize=15,y=.99)
fig.subplots_adjust(left=.085,right=.97,bottom=.22,top=.81,wspace=.18)
fig.savefig(a.out,dpi=180,facecolor='white',bbox_inches='tight',pad_inches=.18)
