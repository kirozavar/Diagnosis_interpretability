"""Visualize fixed-Q key-side routing and held-out candidate head writes."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def plot(path,dst):
    v=json.loads(path.read_text())
    rows=v['rows']; colors={'en':'#297a81','bg':'#a05029'}; labels={'en':'English','bg':'Bulgarian'}
    def choose(kind,lang,split='all'):
        return [r for r in rows if r['mode']==kind and r['lang']==lang and r['split']==split]
    fig,(a,b)=plt.subplots(1,2,figsize=(11.5,4.8),gridspec_kw={'width_ratios':[1.1,1.]})
    for lang in ('en','bg'):
        r=sorted(choose('digit_resid_pre',lang),key=lambda x:x['layer'])
        whole=next(x for x in choose('K_only',lang) if x['label']=='both')['mean_donorward_key_shift']
        a.plot([x['layer'] for x in r],[x['mean_donorward_key_shift'] for x in r],
               '-o',color=colors[lang],ms=4,label=labels[lang])
        a.axhline(whole,color=colors[lang],lw=1,ls=':',alpha=.6)
    heads=sorted({x['label'] for vv in v['selected_discovery'].values() for x in vv},
                 key=lambda h:tuple(map(int,h[1:].split('H'))))
    for j,lang in enumerate(('en','bg')):
        scores={x['label']:x['mean_donorward_key_shift'] for x in choose('digit_head_write',lang,'holdout')}
        b.barh(np.arange(len(heads))+(j-.5)*.32,[scores[h] for h in heads],height=.29,color=colors[lang],label=labels[lang])
    a.set(xlabel='Layer of digit resid_pre swap',ylabel='Mean donorward QK score shift',title='A. When digit keys acquire the drug signal')
    a.set_xticks(range(12))
    a.axhline(0,color='#6d7580',lw=.8,zorder=0)
    b.axvline(0,color='#6d7580',lw=.8,zorder=0)
    b.set(xlabel='Mean donorward QK score shift',title='B. Earlier head writes on held-out templates')
    b.set_yticks(range(len(heads)),heads)
    b.invert_yaxis()
    for ax in (a,b):
        ax.grid(axis='y' if ax is a else 'x',alpha=.16);ax.set_axisbelow(True)
        for side in ('right','top'): ax.spines[side].set_visible(False)
    a.legend(frameon=False,loc='best')
    fig.suptitle('A fixed L11H2 query reads drug-dependent digit keys',fontsize=15,fontweight='bold',y=.99)
    fig.text(.5,.015,'Dotted lines: full donor digit-key swap. Panel B: union of top three discovery heads per language.',ha='center',color='#435264',fontsize=9)
    fig.subplots_adjust(bottom=.20,left=.075,right=.965,wspace=.31,top=.82)
    fig.savefig(dst,facecolor='white',dpi=180,bbox_inches='tight',pad_inches=.15)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('summary',type=Path);p.add_argument('figure',type=Path)
    p=p.parse_args();plot(p.summary,p.figure)
