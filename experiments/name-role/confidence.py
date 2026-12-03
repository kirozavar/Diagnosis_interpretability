"""Exploratory non-oracle certainty measures (not a classifier)."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('features',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
z=list(csv.DictReader(open(a.features)))
def auc(p,q):
    return sum((x>y)+.5*(x==y) for x in p for y in q)/(len(p)*len(q)) if p and q else None
out=[]
for lang in ('en','bg'):
    v=[r for r in z if r['lang']==lang]
    for k in ('native_key_margin','restricted_digit_margin'):
        by=defaultdict(list)
        for r in v:by[r['frame']].append(r)
        raw={s:[abs(float(r[k])) for r in v if int(r['correct'])==s] for s in (0,1)}
        ag=[]; cnt=0
        for f,rr in by.items():
            w={s:[abs(float(r[k])) for r in rr if int(r['correct'])==s] for s in (0,1)}
            if w[0] and w[1]:
                ag.append(auc(w[1],w[0]));cnt+=len(w[0])*len(w[1])
        out.append(dict(lang=lang,feature='absolute '+k,n_correct=len(raw[1]),n_wrong=len(raw[0]),auc=auc(raw[1],raw[0]),
                        mean_correct=float(np.mean(raw[1])),mean_wrong=float(np.mean(raw[0])),within_frame_equal_weight_auc=float(np.mean(ag)) if ag else None,
                        n_mixed_frames=len(ag),n_informative_cross_label_pairs=cnt))
with a.out.open('w') as f:w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
