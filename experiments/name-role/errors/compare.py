"""Summarize frozen-clause correctness vs precomputed signals, one row per note."""
import argparse
import collections as C
import csv
import itertools as I
import json
import statistics as S
from pathlib import Path


def mean(xs):
    return S.fmean(xs) if xs else None


def group(rows, keys):
    out = C.defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return dict(out)


def auc(v, y):
    p, n = [x for x,s in zip(v,y) if s], [x for x,s in zip(v,y) if not s]
    return (sum((a > b) + 0.5 * (a == b) for a,b in I.product(p,n))
            / (len(p)*len(n))) if p and n else None


def delta(v,y):
    p, n = [x for x,s in zip(v,y) if s], [x for x,s in zip(v,y) if not s]
    return mean(p)-mean(n) if p and n else None


def analyze(rows, col, permutations):
    y = [int(x['correct']) for x in rows]
    v = [float(x[col]) for x in rows]
    out = dict(n=len(y), correct=sum(y), correct_mean=mean([x for x,s in zip(v,y) if s]),
               wrong_mean=mean([x for x,s in zip(v,y) if not s]), raw_delta=delta(v,y), auc=auc(v,y))
    for strata in [('frame',),('frame','digit_order'),('frame','name_order')]:
        blocks = group(rows,strata)
        pairs = [([float(x[col]) for x in b],[int(x['correct']) for x in b]) for b in blocks.values()]
        mixed = [(x,s) for x,s in pairs if 0 < sum(s) < len(s)]
        ds = [delta(x,s) for x,s in mixed]
        observed = mean(ds)
        sub = dict(strata_count=len(blocks), mixed_strata=len(mixed), informative_notes=sum(len(s) for x,s in mixed),
                   equal_stratum_delta=observed, within_stratum_auc=mean([auc(x,s) for x,s in mixed]))
        if permutations and ds:
            # Exact enumeration of exchanges conditional on frozen # correct per frame; association only.
            null = [mean(z) for z in I.product(*[[delta(x,[j in p for j in range(len(s))])
                 for p in I.combinations(range(len(s)),sum(s))] for x,s in mixed])]
            sub.update(permutation_n=len(null), permutation_two_sided=sum(abs(z)>=abs(observed)-1e-12 for z in null)/len(null))
        if strata == ('frame',) and ds:
            frame_ds = {k[0]:delta([float(x[col]) for x in b],[int(x['correct']) for x in b]) for k,b in blocks.items()}
            sub['frame_deltas'] = frame_ds
            sub['drop_one_frame_delta'] = {k:mean([z for f,z in frame_ds.items() if f!=k and z is not None]) for k in frame_ds}
        out['within_'+'_'.join(strata)] = sub
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--joined',type=Path,required=True)
    p.add_argument('--metrics',nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    rows=list(csv.DictReader(a.joined.open()))
    assert len(rows)==len(set((r['lang'],r['note_id']) for r in rows))==32
    assert {r['correct'] for r in rows}=={'0','1'}
    out={'method':'Frozen outcomes. One focal query per note, split by language. No causal inference or model fitted; frames repeat across languages; do not pool as 32 independent observations.',
         'languages':{}}
    for (lang,), rr in group(rows,('lang',)).items():
        assert len(rr)==16 and sum(int(r['correct']) for r in rr)==10
        out['languages'][lang]={'outcomes_by_stratum':{},'metrics':{}}
        for keys in [('frame',),('digit_order',),('name_order',),('name_order','digit_order')]:
            out['languages'][lang]['outcomes_by_stratum']['_'.join(keys)]={':'.join(k):{
                'correct':sum(int(x['correct']) for x in v),'n':len(v)} for k,v in group(rr,keys).items()}
        for j,c in enumerate(a.metrics):
            out['languages'][lang]['metrics'][c]=analyze(rr,c,j==0)
    a.out.write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')

if __name__=='__main__':
    main()
