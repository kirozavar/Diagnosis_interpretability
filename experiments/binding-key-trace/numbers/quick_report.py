"""Condensed eligible-case table and exact greedy baseline from output JSON/CSV."""
import csv
import json
from pathlib import Path
from statistics import mean
import sys

base=Path(sys.argv[1] if len(sys.argv)>1 else Path(__file__).with_name('results'))
s=json.loads((base/'summary.json').read_text())
raw=list(csv.DictReader((base/'per_arm.csv').open()))
conditions=('clean','graft_joint','block_joint_matching_position','block_joint_other_source_position',
            'block_joint_both_source_digits','block_all_heads_matching_position',
            'block_all_heads_both_source_digits','block_all_heads_nearby_space_control')
for l in ('en','bg'):
    print(l)
    for c in ('2-8','3-9','5-6','14-41','14-17'):
        rs=[x for x in s['baseline'] if (x['lang'],x['contrast'])==(l,c)]
        if not rs:
            continue
        print(c,'greedy',sum(sum(x['greedy_exact_correct']) for x in rs),'/',2*len(rs))
        for g in s['groups']:
            if not (g['lang']==l and g['contrast']==c and g['subset']=='eligible' and g['condition'] in conditions):
                continue
            if not g['n_arms']:
                print(f"  pos {g['position']}: no eligible arms for {g['condition']}")
                continue
            a=[r for r in raw if (r['lang'],r['contrast'],int(r['position']),r['condition'],r['eligible'])==
               (l,c,g['position'],g['condition'],'True')]
            print('  ',g['position'],g['condition'],'n',g['n_arms'],'correct',g['true_top'],
                  'rival top',sum(r['rival_digit'] and r['top_among_0_to_9']==r['rival_digit'] for r in a) if all(r['rival_digit'] for r in a) else 'n/a',
                  'restricted flips',g['pairwise_flip_arms'],'margin',g['mean_post_pair_margin'],
                  'top digit counts',{d:g[f'top_{d}_count'] for d in range(10) if g[f'top_{d}_count']})
