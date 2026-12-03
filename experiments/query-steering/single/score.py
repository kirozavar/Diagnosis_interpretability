"""Reapply the exact archived amount+unit scorer to the shared unrestricted generations."""
import argparse
import csv
import json
from pathlib import Path
import sys
from collections import defaultdict
import statistics


def first(row,*names):
    for k in names:
        if k in row:
            return row[k]
    raise KeyError(f"Missing any of {names}; columns are {list(row)}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=Path(__file__).with_name('inputs.json'))
    p.add_argument('--pred',type=Path,default=Path(__file__).parent/'results'/'per_prompt.csv')
    p.add_argument('--behavior-zip',type=Path,default=Path('behavior-delivery/Duration_Behavior_and_Patching.zip'))
    p.add_argument('--out',type=Path,default=Path(__file__).parent/'results')
    a=p.parse_args()
    sys.path.insert(0,str(a.behavior_zip.resolve()))
    from score_behavior import parse_output
    raw=json.loads(a.inputs.read_text(encoding='utf-8'))
    gold={r['id']:r for r in raw}
    with a.pred.open(encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    out=[]; groups=defaultdict(list); seen=set()
    for r in rows:
        ident=first(r,'id','prompt_id','example_id')
        g=gold[ident]
        gain9=float(first(r,'gain9','g9','l9_gain','gain_l9','gain_9','l9h2_gain','l9h2','gain_L9H2','L9H2'))
        gain12=float(first(r,'gain12','g12','l12_gain','gain_l12','gain_12','l12h1_gain','l12h1','gain_L12H1','L12H1'))
        txt=first(r,'generation','output','completion','generated_output','greedy_output','raw_output','generated_text','generation_text','exact_generation','greedy')
        assert (ident,gain9,gain12) not in seen;seen.add((ident,gain9,gain12))
        known,value,unit,_=parse_output(txt)
        right=known=='duration' and (value,unit)==(g['amount'],g['unit'])
        expected_arch=g['archived_greedy_output']
        equal_text=txt==expected_arch
        equal_trim=txt.strip()==expected_arch.strip()
        record=dict(**r,amount_expected=g['amount'],unit_expected=g['unit'],unit_detected=unit,amount_detected=value,
                    parsed_kind=known,exact_amount_unit=right,raw_matches_archive=equal_text,trimmed_matches_archive=equal_trim)
        out.append(record); groups[gain9,gain12,g['lang']].append(record)
    expected_config={(u,v) for u in (1.,1.5,2.,3.) for v in (1.,.5,0.)}
    summary=[]
    def is_true(v): return str(v).casefold() in ('true','1','yes')
    baseline={(r['id']):float(r['forced_space_margin']) for r in rows if 'forced_space_margin' in r
              and float(first(r,'gain9','g9','l9_gain','gain_l9','gain_9','l9h2_gain','l9h2','gain_L9H2','L9H2'))==1
              and float(first(r,'gain12','g12','l12_gain','gain_l12','gain_12','l12h1_gain','l12h1','gain_L12H1','L12H1'))==1}
    for (x,y,l),rr in sorted(groups.items(),key=lambda z:(z[0][0],-z[0][1],z[0][2])):
        right=sum(r['exact_amount_unit'] for r in rr)
        diag=[float(r['forced_space_margin']) for r in rr if r.get('forced_space_margin')]
        delta=[float(r['forced_space_margin'])-baseline[r['id']] for r in rr if r.get('forced_space_margin') and r['id'] in baseline]
        summary.append(dict(gain9=x,gain12=y,lang=l,n=len(rr),correct=right,wrong=len(rr)-right,
            archive_equal_raw=sum(r['raw_matches_archive'] for r in rr),
            archive_equal_trimmed=sum(r['trimmed_matches_archive'] for r in rr),
            original_archive_correct=24,n_malformed=sum(r['parsed_kind']=='malformed' for r in rr),
            native_space=sum(is_true(r.get('native_space')) for r in rr) if any('native_space' in r for r in rr) else None,
            mean_teacher_forced_margin=statistics.mean(diag) if diag else None,
            mean_teacher_forced_margin_change=statistics.mean(delta) if delta else None,
            teacher_forced_top=int(sum(is_true(r.get('forced_space_top_correct')) for r in rr)) if diag else None,
            clean_recovery=x==y==1.0))
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'exact_summary.json').write_text(json.dumps(dict(expected_configurations=12,
        completed_configurations=sum(all(len(groups.get((x,y,l),[]))==24 for l in ('en','bg')) for x,y in expected_config),
        summary=summary,n_rows=len(rows)),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for file,data in [('exact_scored.csv',out),('exact_summary.csv',summary)]:
        with (a.out/file).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    for r in summary:
        print(f"L9H2 {r['gain9']:g}, L12H1 {r['gain12']:g}, {r['lang']}: {r['correct']}/{r['n']} exact")

if __name__=='__main__':main()
