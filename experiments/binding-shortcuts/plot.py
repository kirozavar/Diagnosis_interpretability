"""Plot the four ordered circuit readouts for template and language."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def plot(src,out):
    r=json.loads(src.read_text())['readouts']
    fig,ax=plt.subplots(2,2,figsize=(11.2,7.8))
    x=np.arange(4); cats=['A\nBaseline','B\nName after','C\nIntervening name','D\nLong gap']
    colors={'en':'#297a81','bg':'#a05029'}; labels={'en':'English','bg':'Bulgarian'}
    for idx,l in enumerate(('en','bg')):
        off=(idx-.5)*.24
        z=r[l]
        for j,c in enumerate('ABCD'):
            a=z[c]['name_attention']['0']
            ax[0,0].bar(j+off,a['mean_owner_mass'],width=.22,color=colors[l],
                        label=labels[l] if j==0 else None)
            ax[0,0].plot(j+off,a['mean_rival_mass'],'x',color='#283447',ms=6,
                         label='Distractor mass' if j==0 and idx==0 else None,zorder=5)
        ax[0,1].bar(x+off,[z[c]['fixed_query_keys']['key_swap_both'] for c in 'ABCD'],width=.22,color=colors[l])
        for a,k in [(ax[1,0],'digit_attention_both'),(ax[1,1],'exact_greedy_both')]:
            ys=[z[c][k] for c in 'ABCD']
            a.bar(x+off,ys,width=.22,color=colors[l])
            for j,y in enumerate(ys):
                a.text(j+off,y+.55,str(y),ha='center',va='bottom',fontsize=8,color='#233548')
    titles=[('1. L10H3: who does the first digit read?','Attention mass on name tokens'),
            ('2. L11H2: hold the query, swap digit keys','Mean donorward QK score shift'),
            ('3. L11H2: which digit does the answer read?','Notes with both attention ranks correct'),
            ('4. Model: exact duration from both queries','Notes with both greedy answers correct')]
    for a,(title,ylabel) in zip(ax.ravel(),titles):
        a.set_xticks(x,cats);a.set_title(title,loc='left',fontweight='bold',fontsize=11)
        a.set_ylabel(ylabel);a.spines['top'].set_visible(False);a.spines['right'].set_visible(False)
        a.grid(axis='y',alpha=.14);a.set_axisbelow(True)
    ax[0,1].axhline(0,color='.45',lw=.8)
    ax[0,0].legend(loc='best',fontsize=8,frameon=False)
    for a in ax[1]:
        a.set_ylim(0,35)
        a.set_yticks([0,8,16,24,32])
    fig.suptitle('Drug-name attachment versus proximity in Gemma 3 270M',fontweight='bold',fontsize=16,y=.985)
    fig.text(.5,.015,'32 notes per template and language. B’s first digit is before both names: causal attention to either name is exactly zero.',
             ha='center',color='#435264',fontsize=9)
    fig.subplots_adjust(left=.1,right=.97,bottom=.11,top=.88,hspace=.57,wspace=.31)
    fig.savefig(out,dpi=180,bbox_inches='tight',pad_inches=.17,facecolor='white')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('summary',type=Path);p.add_argument('figure',type=Path)
    a=p.parse_args();plot(a.summary,a.figure)
