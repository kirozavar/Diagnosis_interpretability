"""Show representative token/span activations for a specified set of SAE coordinates."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=Path('results'))
    p.add_argument('--ids', nargs='+', type=int, required=True)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    metadata = [json.loads(l) for l in (args.dir/'token_metadata.jsonl').read_text(encoding='utf-8').splitlines()]
    n = sum(len(r['tokens']) for r in metadata)
    with np.load(args.dir/'token_sae.npz',allow_pickle=False) as dat:
        mat = coo_matrix((dat['activation'],(dat['token_index'],dat['feature_index'])),shape=(n,16384)).tocsr()
    out = {}
    for fid in args.ids:
        features = mat[:,fid].toarray().ravel()
        by_lang = {}
        for lang in ('bg','en'):
            first, mapping, contrasts = [], {}, []
            for r in metadata:
                if r['lang'] != lang:
                    continue
                suffix = []
                for i,tok in enumerate(r['tokens']):
                    weight = float(features[r['token_base']+i])
                    piece = r['text'][tok['start']:tok['end']]
                    if tok['region'] == 'duration' and weight > 0:
                        first.append((weight,r['case_id'],piece))
                    if 'near_suffix' in tok['region']:
                        suffix.append((weight,piece))
                if r['variant'] == 'full':
                    mapping[r['case_id']] = suffix
                else:
                    pos = mapping[r['case_id']]
                    for (a,x),(b,y) in zip(pos,suffix):
                        if x != y:
                            raise ValueError(f'Token mismatch: {x} != {y}')
                        if a != b:
                            contrasts.append((a-b,r['case_id'],x,a,b))
            by_lang[lang] = {
                'strongest_duration_tokens': sorted(first,reverse=True)[:6],
                'largest_suffix_increases': sorted((t for t in contrasts if t[0]>0),reverse=True)[:6],
                'largest_suffix_decreases': sorted((t for t in contrasts if t[0]<0))[:6],
            }
        out[fid] = by_lang
    body = json.dumps(out,ensure_ascii=False,indent=2)+'\n'
    if args.out:
        args.out.write_text(body,encoding='utf-8')
    else:
        print(body)

if __name__ == '__main__':
    main()
