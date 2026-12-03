"""Read out candidates on five retained symptom-duration spans in both languages."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix

SPANS = {
    'case-01': ('преди две седмици', 'two weeks earlier'),
    'case-03': ('От два месеца', 'for two months'),
    'case-08': ('преди пет дни', 'five days earlier'),
    'case-13': ('преди 10 дни', '10 days ago'),
    'case-17': ('от десет дни', 'for ten days'),
}
FEATURES = [599,130,483,642]
folder = Path('results')
meta = [json.loads(l) for l in (folder/'token_metadata.jsonl').read_text(encoding='utf-8').splitlines()]
with np.load(folder/'token_sae.npz',allow_pickle=False) as dat:
    mat = coo_matrix((dat['activation'],(dat['token_index'],dat['feature_index'])),
                     shape=(sum(len(r['tokens']) for r in meta),16384)).tocsr()
out = []
for r in meta:
    if r['case_id'] not in SPANS:
        continue
    phrase = SPANS[r['case_id']][r['lang']=='en']
    b = r['text'].rindex(phrase)
    e = b+len(phrase)
    tok = [r['token_base']+i for i,t in enumerate(r['tokens']) if t['start']<e and t['end']>b]
    assert tok
    vals = mat[tok][:,FEATURES].toarray().max(axis=0)
    out.append({'case_id':r['case_id'],'lang':r['lang'],'variant':r['variant'],'phrase':phrase,
                'peak_activations':dict(zip(FEATURES,map(float,vals)))})
assert len(out)==20
(folder/'distractor_check.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
for lang in ('bg','en'):
    for variant in ('full','deleted'):
        sub = [r for r in out if r['lang']==lang and r['variant']==variant]
        print(lang,variant,[(f,sum(r['peak_activations'][f]>0 for r in sub),
                            round(np.median([r['peak_activations'][f] for r in sub]),2)) for f in FEATURES])
