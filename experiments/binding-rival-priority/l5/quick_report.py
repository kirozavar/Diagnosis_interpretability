"""Read the current checkpoint and print concise C attribution comparisons."""
import argparse
import json
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('summary',type=Path,nargs='?',default=Path(__file__).with_name('results')/'summary.json')
a=p.parse_args()
s=json.loads(a.summary.read_text())
print('maximum clean QK deviation from archived decomposition',s['clean_score_vs_archived_partition'])
for lang in ('en','bg'):
    print(lang)
    for r in s['groups']:
        if (r['lang'],r['condition'])!=(lang,'C'):
            continue
        m=r['metrics']
        keys=('clean_margin','post_margin','frozen_pred_margin_delta','fixed_Q_K_margin_delta',
              'fixed_K_Q_margin_delta','cross_margin_delta','full_margin_delta')
        print(r['view'],'n',r['n_notes'],'owner ranks higher',r['post_owner_ranks_higher'],
              {k:round(m[k]['mean'],4) for k in keys})
