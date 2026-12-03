"""Exploratory preexisting C family split: clause (0–3) vs ordinal (4–7)."""
import csv,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])
raw=[r for r in csv.DictReader(open(root/'results/per_prompt.csv')) if r['condition']=='C']
d=defaultdict(list)
for r in raw:
    kind='clause' if int(r['frame'])<4 else 'ordinal'
    d[r['cohort'],r['lang'],kind,float(r['l9h2']),r['note_id']].append(r)
g=defaultdict(list)
for (co,l,k,s,_),z in sorted(d.items()):
    x,y=sorted(z,key=lambda r:int(r['target_slot']));assert int(x['target_slot'])==0 and int(y['target_slot'])==1
    assert x['frame']==y['frame']
    u,v=float(x['forced_space_margin']),float(y['forced_space_margin'])
    g[co,l,k,s].append((int(x['frame']),x['greedy_exact']=='True' and y['greedy_exact']=='True',u,v))
out=[]
for (co,l,k,s),z in sorted(g.items()):
    ff,a,u,v=np.asarray(z).T
    out.append(dict(cohort=co,lang=l,subtype=k,gain=s,n_notes=len(z),both_correct=int(a.sum()),first_margin=float(u.mean()),second_margin=float(v.mean()),query_separation=float((u+v).mean()),first_slot_bias=float(((u-v)/2).mean()),counts_per_frame=';'.join(str(int(a[ff==f].sum())) for f in sorted(set(ff)))))
with (root/'analysis/subtypes.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=out[0].keys());w.writeheader();w.writerows(out)
