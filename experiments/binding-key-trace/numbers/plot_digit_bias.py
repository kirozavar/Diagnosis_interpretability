"""Show which of 0–9 wins after the selected direct digit edge block."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=Path(__file__).with_name('results'))
    parser.add_argument('--out',type=Path,default=Path(__file__).with_name('Digit_Bias.png'))
    parser.add_argument('--subset',choices=('all','eligible'),default='eligible')
    cfg=parser.parse_args()
    with (cfg.results/'groups.csv').open() as f:
        rows=list(csv.DictReader(f))
    roles=[('2-8',1),('3-9',1),('5-6',1),('14-41',1),('14-41',2),('14-17',1),('14-17',2)]
    fig,axes=plt.subplots(1,2,figsize=(11.9,5.7))
    for l,name,ax in zip(('en','bg'),('English','Bulgarian'),axes):
        block=[]
        for c,p in roles:
            condition='block_joint_both_source_digits' if c in ('14-41','14-17') else 'block_joint_matching_position'
            g=next(r for r in rows if (r['lang'],r['contrast'],int(r['position']),r['condition'],r['subset'])==
                   (l,c,p,condition,cfg.subset))
            n=int(g['n_arms'])
            cts=np.array([int(g[f'top_{k}_count']) for k in range(10)])
            block.append((n,cts))
        values=np.stack([cts/n if n else np.zeros(10) for n,cts in block])
        ax.imshow(values,cmap='Blues',vmin=0,vmax=1,aspect='auto')
        ax.set_xticks(range(10),labels=tuple(map(str,range(10))))
        ax.set_yticks(range(len(roles)),labels=[f'{c.replace("-", " / ")}  ·  digit {p}  (n={n})'
                                               for (c,p),(n,_) in zip(roles,block)])
        ax.set_title(name)
        ax.set_xlabel('Highest-logit digit among 0–9')
        for j,(n,cts) in enumerate(block):
            for d,ct in enumerate(cts):
                if ct:
                    ax.text(d,j,str(ct),color='white' if ct/n>.55 else '#12243c',ha='center',va='center',fontweight='bold')
                elif not n and d==4:
                    ax.text(d,j,'No eligible pairs',color='#525d71',ha='center',va='center',fontsize=8)
        ax.tick_params(axis='both',length=0)
        for sp in ax.spines.values():sp.set_visible(False)
    fig.suptitle('After blocking note-digit attention in L11H2 and L12H1',fontweight='bold',y=.99)
    fig.text(.5,.015,f'Counts over {cfg.subset} arms. Both source digits were blocked for two-digit quantities; digit 2 uses the true digit 1 prefix.',
             ha='center',va='bottom',fontsize=9,color='#45546b')
    fig.tight_layout(rect=(0,.06,1,.95))
    fig.savefig(cfg.out,dpi=180,bbox_inches='tight')


if __name__=='__main__':
    main()
