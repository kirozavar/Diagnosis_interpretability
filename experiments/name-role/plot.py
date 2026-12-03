"""Role transfer through the fixed L16H3 → L17H2 key path."""
import csv,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
x=list(csv.DictReader(open(sys.argv[1])))
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'font.size':10,'axes.labelcolor':'#26384d','axes.edgecolor':'#b9c9d6'})
fig,axs=plt.subplots(1,2,figsize=(11.8,5.25),sharey=True);fig.patch.set_facecolor('#f8fafc')
for ax,lang,label,early in zip(axs,('en','bg'),('English','Bulgarian'),(5,9)):
    rr=sorted([r for r in x if r['lang']==lang],key=lambda r:int(r['layer']))
    l=np.array([int(r['layer']) for r in rr]); c=np.array([float(r['writer_owner_minus_rival']) for r in rr])
    ax.set_facecolor('white'); ax.set_axisbelow(True);ax.grid(axis='y',alpha=.16);ax.axhline(0,color='#899caf',lw=.8)
    ax.plot(l,c,color='#176c5c',lw=2.5,marker='o',ms=4,label='Owner minus rival transfer')
    o=np.array([float(r['writer_owner_delta']) for r in rr]); rv=np.array([float(r['writer_rival_delta']) for r in rr])
    ax.plot(l,o,color='#3c77a9',ls='--',lw=1.65,label='Owner donor vs untouched A')
    ax.plot(l,rv,color='#af5934',ls='--',lw=1.65,label='Rival donor vs untouched A')
    ax.axvline(early,color='#788ea3',ls=':',lw=1.15)
    ax.annotate(f'Input to L{early}',xy=(early,c[early]),xytext=(early+.25,.30),color='#344e63',fontsize=9,
                arrowprops=dict(arrowstyle='-',color='#788ea3',lw=1))
    ax.set_title(label,loc='left',pad=10,fontweight='bold',color='#122d44');ax.set_xlim(0,16.3);ax.set_xticks(range(0,17,2))
    ax.set_xlabel('Decoder block whose input was patched')
axs[0].set_ylabel('Change in focal digit QK logit (fixed query)')
axs[0].set_ylim(-.315,.338)
hh,labels=axs[0].get_legend_handles_labels()
fig.legend(hh,labels,ncol=3,loc='lower center',bbox_to_anchor=(.50,.075),frameon=False,fontsize=9)
fig.suptitle('Name-state patches reveal role information upstream of L16H3',x=.12,y=.975,ha='left',fontsize=17,fontweight='bold',color='#122d44')
fig.text(.12,.905,'Same drug name, fixed A recipient  |  Only the resulting L16H3 write is passed to the L17H2 key',color='#486176',fontsize=10)
fig.subplots_adjust(left=.12,right=.977,top=.81,bottom=.22,wspace=.15)
fig.savefig(sys.argv[2],dpi=180,facecolor=fig.get_facecolor())
