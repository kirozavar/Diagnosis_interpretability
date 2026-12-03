"""Accuracy at each non-oracle gain pair; each cell shows complete note counts."""
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.ticker import FixedLocator
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('two',type=Path);p.add_argument('single',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'font.size':10})
two={(r['lang'],r['condition'],float(r['l9h2']),float(r['l12h1'])):int(r['both_correct']) for r in csv.DictReader(open(a.two)) if r['cohort']=='factorial'}
one={(r['lang'],float(r['gain9']),float(r['gain12'])):int(r['correct']) for r in csv.DictReader(open(a.single))}
g9=[1.,1.5,2.,3.];g12=[1.,.5,0.]
fig,aa=plt.subplots(2,4,figsize=(11.8,5.25))
fig.patch.set_facecolor('#f8fafc')
cmap=LinearSegmentedColormap.from_list('teal',['#f0f3f6','#b0d1db','#3a844f','#12374c'])
cm1=LinearSegmentedColormap.from_list('warn',['#e8c1aa','#f3e7d6','#e4ecf1','#176c5c'])
for k,lang in enumerate(('en','bg')):
    for j,c in enumerate(('A','C','P','single')):
        ax=aa[k,j];n=32 if j<3 else 24
        z=np.array([[two[lang,c,u,v] if j<3 else one[lang,u,v] for u in g9] for v in g12])
        if j<3:art=ax.imshow(z,vmin=0,vmax=32,cmap=cmap,aspect='auto')
        else:ax.imshow(z,vmin=18,vmax=24,cmap=cm1,aspect='auto')
        for y in range(3):
            for x in range(4):
                t=int(z[y,x]); light=(j<3 and t>21) or (j==3 and t>=24)
                ax.text(x,y,str(t),ha='center',va='center',fontweight='bold',color='#ffffff' if light else '#112f45',fontsize=12)
        ax.add_patch(plt.Rectangle((-.5,-.5),1,1,fill=False,edgecolor='#d78f36',linewidth=2,clip_on=False))
        ax.set_xticks(range(4),['1','1.5','2','3'],color='#415469');ax.set_yticks(range(3),['1','0.5','0'] if j==0 else ['', '', ''],color='#415469')
        ax.tick_params(length=0)
        if k==0:ax.set_title(['A · Simple','C · Competitor',"C′ · Rival named first",'Single-drug controls'][j],loc='left',pad=10,fontsize=11,fontweight='bold',color='#122d44')
        if j==0:ax.set_ylabel('English' if k==0 else 'Bulgarian',fontweight='bold',color='#122d44')
        if k==1:ax.set_xlabel('L9H2 gain',color='#415469')
        for y in [.5,1.5]:ax.axhline(y,color='white',linewidth=1.5)
        for x in [.5,1.5,2.5]:ax.axvline(x,color='white',linewidth=1.5)
fig.suptitle('Non-oracle gain sweep: exact duration answers',x=.09,y=.965,ha='left',fontsize=17,fontweight='bold',color='#122d44')
fig.text(.09,.892,'Gemma 3 270M  |  Same gain on every prompt  |  Both queries correct out of 32; single-drug copying out of 24',color='#486176',fontsize=9.6)
fig.text(.09,.095,'Rows: L12H1 gain. Orange outline: unmodified baseline. The 25% independent-guess benchmark is 8/32.',color='#486176',fontsize=9.1)
fig.subplots_adjust(left=.09,right=.977,top=.79,bottom=.22,wspace=.31,hspace=.46)
fig.savefig(a.out,dpi=180,facecolor=fig.get_facecolor())
