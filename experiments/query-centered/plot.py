"""Competitor performance by wording family and centered gain."""
import argparse,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('summary');p.add_argument('subtypes');p.add_argument('output');a=p.parse_args()
x=[r for r in csv.DictReader(open(a.summary)) if r['condition']=='C']
s={(r['cohort'],r['lang'],r['subtype'],float(r['gain'])):int(r['both_correct']) for r in csv.DictReader(open(a.subtypes))}
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'font.size':10,'axes.labelcolor':'#26384d','axes.edgecolor':'#b9c9d6'})
g=[1.,1.5,2.,3.,5.,8.]
fig,(aa,b)=plt.subplots(1,2,figsize=(11.8,5.25));fig.patch.set_facecolor('#f8fafc')
c={'en':'#2063ad','bg':'#bd6328'}
for ax,t in zip((aa,b),('A  |  Improvement depends on the wording','B  |  Second-query margins increase')):
    ax.set_title(t,loc='left',fontweight='bold',pad=11,color='#122d44');ax.set_facecolor('#ffffff');ax.set_axisbelow(True)
labels=[('original','en','EN · Original C'),('original','bg','BG · Original C'),('factorial','en','EN · C + trailing sentence'),('factorial','bg','BG · C + trailing sentence')]
for j,(kind,colour) in enumerate([('clause','#617283'),('ordinal','#0c8279')]):
    ys=np.arange(4)+(j-.5)*.24
    vals=[s[co,l,kind,8.] for co,l,k in labels]
    aa.barh(ys,vals,height=.19,color=colour,label=f'{kind.capitalize()} wording · 8×')
    base=[s[co,l,kind,1.] for co,l,k in labels]
    aa.scatter(base,ys,edgecolor=colour,facecolor='white',s=30,linewidths=1.5,zorder=3,label='Unmodified baseline' if j==0 else None)
    for y,z in zip(ys,vals):aa.text(z+.38,y,str(z),va='center',color=colour,fontsize=9,fontweight='bold')
aa.set_yticks(range(4),[k for co,l,k in labels])
aa.invert_yaxis();aa.set_xlim(-.35,16.3);aa.set_xticks([0,4,8,12,16])
aa.axvline(4,ls=':',color='#667786',lw=1,alpha=.8)
aa.grid(axis='x',alpha=.16)
aa.set_xlabel('Notes with both durations correct (out of 16)')
aa.legend(loc='lower left',bbox_to_anchor=(0,-.47),frameon=False,fontsize=8,ncol=2)
xx=np.arange(len(g))
for q,co,sty,mark in [('C + trailing sentence','factorial','-','o'),('Original C','original','--','s')]:
    for l in ['en','bg']:
        ix={float(r['l9h2']):float(r['mean_second_margin']) for r in x if r['cohort']==co and r['lang']==l}
        b.plot(xx,[ix[v] for v in g],label=f'{l.upper()} · {q}',marker=mark,color=c[l],linestyle=sty,lw=2,ms=5 if sty=='-' else 3.5,markerfacecolor=c[l] if sty=='-' else 'white')
b.set_xticks(xx,[f'{v:g}×' for v in g]);b.set_xlabel('Gain on the query-centered component')
b.set_ylabel('Requested minus rival digit (logits)')
b.axhline(0,color='#667786',linestyle=':',lw=1.3);b.set_ylim(-1.05,.13);b.grid(axis='y',alpha=.2)
b.text(.04,.91,'Equal digit logits',transform=b.transAxes,color='#4b6478',fontsize=8.5)
b.legend(loc='lower left',bbox_to_anchor=(0,-.47),frameon=False,fontsize=8,ncol=2)
fig.suptitle('Steering the query-dependent part of L9H2',x=.18,y=.975,ha='left',fontsize=18,fontweight='bold',color='#122d44')
fig.text(.18,.905,'Gemma 3 270M  |  Fixed note, all visible drug names in the center  |  1× is unmodified',color='#486176',fontsize=9.6)
fig.subplots_adjust(left=.18,right=.977,top=.81,bottom=.30,wspace=.31)
fig.savefig(a.output,dpi=180,facecolor=fig.get_facecolor())
