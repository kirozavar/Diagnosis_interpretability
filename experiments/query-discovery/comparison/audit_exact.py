"""Frame-clustered effect intervals for reciprocal exact holdout interventions."""
import json,csv,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
p=Path(sys.argv[1])
m=json.loads((p/'summary.json').read_text())
controls=[r['name'] for r in m['controls']]
by=defaultdict(list)
for r in csv.DictReader(open(p/'per_prompt.csv')):
    sign=(-1)**int(r['target_slot'])
    cell=r['lang']+'_'+r['condition'];frame=int(r['frame'])
    for k in (cell,r['condition'],'all'):
        by[k,frame].append([sign*(float(r['clean'])-float(r[c])) for c in controls])
rng=np.random.default_rng(20261203); ranked={}
for g in sorted({k for k,_ in by}):
    mat=np.array([np.mean(v,axis=0) for (a,b),v in sorted(by.items()) if a==g])
    ix=rng.integers(len(mat),size=(10000,len(mat)))
    draw=mat[ix].mean(1)
    ranked[g]={c:{'mean':float(mat[:,j].mean()),'frame_values':mat[:,j].tolist(),'frame_bootstrap_95':np.quantile(draw[:,j],[.025,.975]).tolist()} for j,c in enumerate(controls)}
(p/'frame_bootstrap.json').write_text(json.dumps(ranked,indent=2))
