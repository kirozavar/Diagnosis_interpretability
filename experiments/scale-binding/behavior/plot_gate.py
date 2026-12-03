"""Bilingual exact behavior on the fixed zero-/three-shot gate."""
import csv,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
x=list(csv.DictReader(open(sys.argv[1]))); s=list(csv.DictReader(open(sys.argv[2])))
g={(r['cohort'],r['lang'],r['shot'],r['condition'],r['family']):int(r['both_exact'])/int(r['n_notes']) for r in x}
ss={(r['lang'],r['shot'],r['condition']):int(r['exact'])/int(r['n_prompts']) for r in s}
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'font.size':10,'axes.labelcolor':'#26384d','axes.edgecolor':'#b9c9d6'})
fig,axs=plt.subplots(1,2,figsize=(11.8,5.25));fig.patch.set_facecolor('#f8fafc')
pairs=[('en','0','EN · Zero-shot','#215ab2'),('bg','0','BG · Zero-shot','#148176'),('en','3','EN · Three-shot','#95abd7'),('bg','3','BG · Three-shot','#a7c7bd')]
cat=[('factorial','A','all','A'),('factorial','C','all','C'),('factorial','P','all','C′'),('factorial','Q','all','C″'),('original','C','clause','Original\nC clauses')]
for ax,title in zip(axs,['A  |  Both queried durations correct','B  |  Single-drug behavior']):
    ax.set_title(title,loc='left',pad=10,fontweight='bold',color='#122d44');ax.set_facecolor('white')
    ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);ax.set_ylim(0,1.065)
    ax.set_yticks(np.arange(0,1.01,.25),[f'{int(i*100)}%' for i in np.arange(0,1.01,.25)])
for j,(l,sh,label,col) in enumerate(pairs):
    zz=(j-1.5)*.19
    axs[0].bar(np.arange(5)+zz,[g[co,l,sh,c,f] for co,c,f,_ in cat],width=.16,color=col,label=label)
    axs[1].bar(np.arange(2)+zz,[ss[l,sh,c] for c in ('single_explicit','single_none')],width=.16,color=col,label=label)
axs[0].axhline(.25,ls=':',lw=1.3,color='#445669',alpha=.8)
axs[0].annotate('25% two-choice reference',xy=(.02,.25),xycoords=('axes fraction','data'),xytext=(0,5),textcoords='offset points',color='#4b6478',fontsize=8)
axs[0].set_xticks(range(5),[name for *_,name in cat])
axs[1].set_xticks(range(2),['Copy explicit duration','Abstain on missing duration'])
handles,labels=axs[0].get_legend_handles_labels()
fig.legend(handles,labels,ncol=4,loc='lower center',bbox_to_anchor=(.51,.092),frameon=False)
fig.suptitle('Gemma 3 1B: zero-shot binding improves, abstention does not',x=.12,y=.975,ha='left',fontsize=17,fontweight='bold',color='#122d44')
fig.text(.12,.906,'Pretrained BF16  |  English and Bulgarian  |  Unrestricted greedy generation on fixed synthetic notes',color='#486176',fontsize=9.6)
fig.subplots_adjust(left=.12,right=.977,top=.81,bottom=.24,wspace=.27)
fig.savefig(sys.argv[3],dpi=180,facecolor=fig.get_facecolor())
