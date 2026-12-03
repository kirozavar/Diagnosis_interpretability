"""Both-query behavior gates and wording-frame paired comparisons."""
import argparse,csv,json
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
B=lambda x:x=='True'
def load(p):return list(csv.DictReader(open(p)))
def write(p,z):
    if not z:return
    with p.open('w') as f:w=csv.DictWriter(f,fieldnames=z[0]);w.writeheader();w.writerows(z)
def score_rows(raw):
    note=defaultdict(list); singles=defaultdict(list)
    for r in raw:
        k=(r['cohort'],r['lang'],int(r['shot']),r['condition'])
        if r['condition'].startswith('single'):singles[k].append(r)
        else:
            note[k+('all',r['note_id'])].append(r)
            if r['condition']=='C':note[k+(r['family'],r['note_id'])].append(r)
    groups=defaultdict(list)
    for idx,rr in note.items():
        rr.sort(key=lambda r:r['target_slot'])
        if len(rr)!=2:continue
        assert [x['target_slot'] for x in rr]==['0','1']
        a,b=rr
        assert a['template']==b['template']
        groups[idx[:-1]].append(dict(frame=int(a['template']),first=B(a['exact']),second=B(b['exact']),note_id=idx[-1],native=int(B(a['natural_space']))+int(B(b['natural_space']))))
    rng=np.random.default_rng(20261203); summary=[]
    for (co,l,shot,c,f),rr in sorted(groups.items()):
        ok={r['note_id']:r['first'] and r['second'] for r in rr};n=len(rr)
        ff=defaultdict(list)
        for r in rr:ff[r['frame']].append(ok[r['note_id']])
        k=sorted(ff);u=np.array([np.mean(ff[j]) for j in k]);bs=rng.integers(len(k),size=(10000,len(k)))
        ci=np.quantile(u[bs].mean(1),[.025,.975])
        peer={r['note_id']:r['first'] and r['second'] for r in groups.get((co,l,0,c,f),[])}
        common=ok.keys() & peer.keys()
        entry=dict(cohort=co,lang=l,shot=shot,condition=c,family=f,n_notes=n,
                   both_exact=sum(ok.values()),first_exact=sum(r['first'] for r in rr),second_exact=sum(r['second'] for r in rr),
                   chance_reference=n/4,above_reference=sum(ok.values())>n/4,frame_ci_low=float(ci[0]),frame_ci_high=float(ci[1]),
                   positive_frames=sum(s>0 for s in u),above_reference_frames=sum(s>.25 for s in u),
                   counts_per_frame=';'.join(str(sum(ff[j])) for j in k),native_space=sum(r['native'] for r in rr),
                   paired_vs_zero_n=len(common),notes_gained_vs_zero=sum(ok[i] and not peer[i] for i in common),notes_lost_vs_zero=sum(not ok[i] and peer[i] for i in common))
        summary.append(entry)
    single_rows=[]
    for (co,l,shot,c),rr in sorted(singles.items()):
        single_rows.append(dict(cohort=co,lang=l,shot=shot,condition=c,n_prompts=len(rr),exact=sum(B(r['exact']) for r in rr),
            clear_abstention=sum(B(r['clear_abstention']) for r in rr),valid_duration=sum(bool(r['parsed_amount'] and r['parsed_unit']) for r in rr),
            malformed=sum(not B(r['well_formed']) for r in rr),native_space=sum(B(r['natural_space']) for r in rr)))
    return summary,single_rows
def main(a):
    rows=load(a.raw); summary,single_rows=score_rows(rows)
    a.out.mkdir(parents=True,exist_ok=True)
    write(a.out/'binding.csv',summary);write(a.out/'single.csv',single_rows)
    meta={'n_prompts':len(rows),'unrestricted_both_queries':True,'exact_abstention':'NONE; clear alternate abstentions separately','chance_reference':.25,'frame_bootstrap':'8 or 4 wording frames, exploratory; language/prompt/template cells separate.'}
    (a.out/'audit.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('out',type=Path);main(p.parse_args())
