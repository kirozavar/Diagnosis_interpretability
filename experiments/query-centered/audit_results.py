"""Cross-replay baseline and measure query separation versus first-slot bias."""
import csv,json,sys
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])
read=lambda x:list(csv.DictReader(open(x)))
live=read(root/'results/per_prompt.csv')
prior=read('query-steering/two/per_prompt.csv')+read('query-steering/single/results/per_prompt.csv')
base={(r['cohort'],r['id']):r for r in prior if r['l9h2']==r['l12h1']=='1.0'}
seen={(r['cohort'],r['id']):r for r in live if r['l9h2']=='1.0'}
assert len(base)==len(seen)==688 and set(base)==set(seen)
assert all(seen[k]['raw_output']==base[k]['raw_output'] and seen[k]['tokens']==base[k]['tokens'] and seen[k]['greedy_exact']==base[k]['greedy_exact'] for k in seen)
e=max(abs(float(seen[k]['forced_space_margin'])-float(base[k]['forced_space_margin'])) for k in seen)
assert e<3e-4,e
single={}
for r in live:
    if r['cohort']!='single':continue
    k=r['lang'],r['l9h2']
    group=single.setdefault(k,Counter())
    group['n']+=1
    group['correct']+=r['greedy_exact']=='True'
    group['exact_baseline_replay']+=r['raw_output']==base[r['cohort'],r['id']]['raw_output']
assert all(q['n']==q['correct']==q['exact_baseline_replay']==24 for q in single.values())
cal=read(root/'results/calibration.csv')
cal_groups=defaultdict(list)
for r in cal:cal_groups[r['cohort'],r['lang'],r['condition']].append(r)
cn={f'{co}:{l}:{cond}':dict(n=len(z),actual_norm_mean=float(np.mean([float(r['current_norm']) for r in z])),
    centered_norm_mean=float(np.mean([float(r['centered_norm']) for r in z])),centered_fraction_mean=float(np.mean([float(r['centered_fraction']) for r in z])),
    names_per_prompt=sorted(set(int(r['n_names']) for r in z))) for (co,l,cond),z in sorted(cal_groups.items())}
summary=read(root/'analysis/summary.csv')
for r in summary:
    x=float(r['mean_first_margin']);y=float(r['mean_second_margin'])
    r['first_slot_bias']=(x-y)/2
    r['query_separation']=x+y
from contextlib import ExitStack
with (root/'analysis/summary_with_bias.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
report={'clean_baseline_raw_replays':len(seen),'baseline_margin_max_diff':e,'single':{f'{k[0]}:{k[1]}':v for k,v in single.items()},'vector_info':cn}
(root/'analysis/cross_replay.json').write_text(json.dumps(report,indent=2))
