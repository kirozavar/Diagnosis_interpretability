"""Prespecified screening-only selection from EAP frames 0–3."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('scores',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
z=np.load(a.scores/'edge_scores_by_frame.npz')
sel=z['template']<=3
num=z['signed_sum'][sel].sum(0);count=z['n_arms'][sel].sum(0)
ew=num/count[:,None,None].clip(1)
roles=z['roles']; senders=z['sender']; receivers=z['receiver']
valid=z['valid_edge'].astype(bool)
rr=[]
for role in range(1,len(roles)):
 for ij in np.argwhere(valid):
  u,v=ij
  if receivers[v]=='final':continue  # no bypass-only direct readout as discovery candidate
  rr.append((float(ew[role,u,v]),str(senders[u]),str(receivers[v]),str(roles[role])))
rr.sort(reverse=True)
specs=json.load(open(Path(__file__).with_name('known_controls.json')))
for i,(est,source,target,role) in enumerate(rr[:2]):
    specs.append(dict(name=f'top_edge_{i+1}_{source}_to_{target}_at_{role}',edges=[[source,target,role]],screen_signed_estimate=est))
# An early recipient is allowed to win this predeclared check independently of late copy heads.
alt=next((x for x in rr if x[2].startswith(('L8','L9','L10')) and 'H' in x[2]),None)
if alt and alt not in rr[:2]:
    est,source,target,role=alt
    specs.append(dict(name=f'early_edge_{source}_to_{target}_at_{role}',edges=[[source,target,role]],screen_signed_estimate=est))
# All head/position node scores; select the best non-prior head, separately for A and C.
node=defaultdict(list)
with open(a.scores/'head_scores.csv') as f:
    for r in csv.DictReader(f):
        l,h=int(r['layer']),int(r['head'])
        if int(r['template'])<=3 and (l,h) not in ((10,3),(11,2),(12,1)):
            node[r['condition'],l,h,r['position_role'],r['id']].append(float(r['signed_score']))
s=defaultdict(list)
for (c,l,h,role,_),v in node.items():s[c,l,h,role].append(sum(v))
seen=set()
for cond in ['A','C']:
    means=[(float(np.mean(v)),l,h,role) for (c,l,h,role),v in s.items() if c==cond]
    est,l,h,role=max(means)
    if (l,h,role) not in seen:
        specs.append(dict(name=f'novel_head_L{l}H{h}_{role}',patch=[[l,h,role]],screen_condition=cond,screen_signed_estimate=est))
        seen.add((l,h,role))
alternatives=[q for q in specs if q['name'].startswith('novel_head_')]
if alternatives:
    q=alternatives[0]
    specs.append(dict(name='L11H2_plus_'+q['name'],patch=[[11,2,'answer'],*q['patch']]))
a.out.write_text(json.dumps(specs,indent=2))
