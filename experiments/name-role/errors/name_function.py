"""One owner-minus-rival transplant contrast per C donor note, with frozen labels."""
import argparse
import csv
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',type=Path,default=Path('name-role/errors/results/case_features.csv'))
    p.add_argument('--sweep',type=Path,default=Path('name-role/sweep/sweep.csv'))
    p.add_argument('--out',type=Path,default=Path('name-role/errors/results/name_function_per_note.csv'))
    a=p.parse_args()
    base=list(csv.DictReader(a.cases.open()))
    layers={'5','10','16'}
    source={}
    for s in csv.DictReader(a.sweep.open()):
        if s['layer'] not in layers:continue
        k=(s['lang'],s['donor_note_id'],s['layer'],s['donor_role'])
        assert k not in source
        source[k]=s
    rows=[]
    for b in base:
        k=b['lang'],b['note_id'].removeprefix('original:')
        r={x:b[x] for x in ('lang','note_id','correct','frame','name_order','digit_order')}
        for l in sorted(layers,key=int):
            x,y=[source[k+(l,role)] for role in ('owner','rival')]
            assert x['a_id']!=y['a_id'] and x['drug']!=y['drug']
            assert x['frame']==y['frame']==b['frame']
            assert x['digit_order']==y['digit_order']==b['digit_order']
            # Raw transplanted minus intact recipient, using fixed-Q writer-only read.
            owner,rival=[float(t['writer_only_delta']) for t in (x,y)]
            r.update({f'L{l}_owner':owner,f'L{l}_rival':rival,f'L{l}_owner_minus_rival':owner-rival,
                f'L{l}_owner_recipient':x['a_id'],f'L{l}_rival_recipient':y['a_id'],
                f'L{l}_owner_donor':x['donor_id'],f'L{l}_rival_donor':y['donor_id']})
        rows.append(r)
    assert len(rows)==len(set(r['note_id'] for r in rows))==32
    with a.out.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)

if __name__=='__main__':main()
