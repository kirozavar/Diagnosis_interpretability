"""Frame-paired gain and combination analysis with exact-duration greedy outcomes."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
TR={'True':True,'False':False}
def read(p):
    z=list(csv.DictReader(open(p)))
    for r in z:
        for k in ('l9h2','l12h1','forced_space_margin'):r[k]=float(r[k])
        for k in ('target_slot','expected'):r[k]=int(r[k])
        for k in ('greedy_exact','native_space','forced_space_top_correct'):r[k]=TR[r[k]]
    return z
def write(p,rows):
    with open(p,'w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def main(a):
    rows=read(a.raw)
    rng=np.random.default_rng(20261203); grouped=defaultdict(list)
    for r in rows:grouped[r['cohort'],r['lang'],r['condition'],r['l9h2'],r['l12h1']].append(r)
    def pair(z):
        d=defaultdict(dict)
        for r in z:
            assert r['target_slot'] not in d[r['note_id']]
            d[r['note_id']][r['target_slot']]=r
        return {k:[v[0],v[1]] for k,v in d.items() if len(v)==2}
    brief=[]; boots=[]
    for (co,l,c,g,h),r in sorted(grouped.items()):
        z=pair(r);ctrl=pair(grouped[co,l,c,1.,1.])
        ids=sorted(z.keys() & ctrl.keys());n=len(ids)
        if not n:continue
        xa=np.array([[p['greedy_exact'] for p in z[k]] for k in ids]);xb=np.array([[p['greedy_exact'] for p in ctrl[k]] for k in ids])
        aBoth=xa.all(1);bBoth=xb.all(1)
        mz=np.array([[p['forced_space_margin'] for p in z[k]] for k in ids])
        mb=np.array([[p['forced_space_margin'] for p in ctrl[k]] for k in ids])
        frame=np.array([int(z[k][0]['frame']) for k in ids])
        pars=[[t['parsed_amount'] for t in z[k]] for k in ids]
        fs=[str(z[k][0]['expected']) for k in ids]
        fsb=sum(x[0]==x[1]==f for x,f in zip(pars,fs))
        sf=sum(x[0]==x[1]==str(z[k][1]['expected']) for k,x in zip(ids,pars))
        ev=dict(cohort=co,lang=l,condition=c,l9h2=g,l12h1=h,n_notes=n,
            both_correct=int(aBoth.sum()),n_first_correct=int(xa[:,0].sum()),n_second_correct=int(xa[:,1].sum()),
            notes_gained=int((aBoth & ~bBoth).sum()),notes_lost=int((~aBoth & bBoth).sum()),first_digit_for_both=fsb,second_digit_for_both=sf,
            mean_first_margin=float(mz[:,0].mean()),mean_second_margin=float(mz[:,1].mean()),
            delta_first_margin=float((mz[:,0]-mb[:,0]).mean()),delta_second_margin=float((mz[:,1]-mb[:,1]).mean()),
            gain_note_pct=float((aBoth.mean()-bBoth.mean())*100),above_chance_count=bool(aBoth.mean()>.25),
            native_space=sum(q['native_space'] for k in ids for q in z[k]),
            first4_correct=int(aBoth[frame<4].sum()),first4_n=int((frame<4).sum()),last4_correct=int(aBoth[frame>=4].sum()),last4_n=int((frame>=4).sum()),
            note_ids_total=len(z))
        brief.append(ev)
        frame_data=np.stack([aBoth.astype(float),aBoth.astype(float)-bBoth.astype(float),mz[:,1]-mb[:,1]],axis=1)
        xf=np.stack([frame_data[frame==f].mean(0) for f in np.unique(frame)])
        if len(xf)>1:
            takes=rng.integers(len(xf),size=(10000,len(xf)))
            q=np.quantile(xf[takes].mean(1),[.025,.975],axis=0)
            boots.append({k:ev[k] for k in ('cohort','lang','condition','l9h2','l12h1')}|dict(desc='Exploratory percentile intervals across archived wording frames; not multiplicity adjusted.',frame_count=len(xf),both_accuracy_95=q[:,0].tolist(),paired_gain_95=q[:,1].tolist(),second_margin_shift_95=q[:,2].tolist()))
    idx={(r['cohort'],r['lang'],r['condition'],r['l9h2'],r['l12h1']):r for r in brief}
    interaction=[]
    for k,r in idx.items():
        co,l,c,g,h=k
        if g==1 or h==1:continue
        spec=[r,idx.get((co,l,c,g,1.)),idx.get((co,l,c,1.,h)),idx.get((co,l,c,1.,1.))]
        if any(x is None for x in spec):continue
        if len({x['n_notes'] for x in spec})!=1:continue
        a1,b,d,e=spec
        interaction.append({f:r[f] for f in ('cohort','lang','condition','l9h2','l12h1','n_notes')} |
            {'both_joint':a1['both_correct'],'both_l9_only':b['both_correct'],'both_l12_only':d['both_correct'],'both_clean':e['both_correct'],
             'both_count_interaction':a1['both_correct']-b['both_correct']-d['both_correct']+e['both_correct'],
             'second_margin_interaction':a1['mean_second_margin']-b['mean_second_margin']-d['mean_second_margin']+e['mean_second_margin']})
    a.out.mkdir(parents=True,exist_ok=True)
    write(a.out/'summary.csv',brief)
    if interaction:write(a.out/'interactions.csv',interaction)
    (a.out/'bootstrap_by_frame.json').write_text(json.dumps(boots,indent=2))
    if a.prior:
        archived={(r['id']):r for r in csv.DictReader(open(a.prior))}
        clean=[r for r in rows if r['cohort']=='original' and r['l9h2']==1. and r['l12h1']==1.]
        assert all(r['greedy_exact']==TR[archived[r['id']]['exact_correct']] for r in clean)
        compare=sum(r['raw_output']==archived[r['id']]['generation'] for r in clean)
        (a.out/'archival_audit.json').write_text(json.dumps(dict(same_clean_labels=len(clean),same_output_strings=compare)))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('out',type=Path);p.add_argument('--prior',type=Path);main(p.parse_args())
