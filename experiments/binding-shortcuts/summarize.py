"""Descriptive, frame-clustered summary of the preregistered shortcut test."""
import argparse,csv,json
from pathlib import Path
import numpy as np

def load(d,name):
    return list(csv.DictReader((d/name).open(encoding='utf-8')))
def yes(x,k):
    return x[k]=='True'
def mean(rows,k):
    return float(np.mean([float(r[k]) for r in rows]))
def notes_both(rows,k):
    ids=sorted({r['note_id'] for r in rows})
    assert all(sum(r['note_id']==x for r in rows)==2 for x in ids)
    return sum(all(yes(r,k) for r in rows if r['note_id']==x) for x in ids)
def bootstrap_frame(rows,value):
    ids=sorted({r['frame'] for r in rows})
    y=np.array([np.mean([value(x) for x in rows if x['frame']==i]) for i in ids])
    rng=np.random.default_rng(20261203)
    return np.quantile(rng.choice(y,size=(6000,len(y)),replace=True).mean(1),[.025,.975]).tolist()
def groupq(a,k,w,g):
    v={}
    for s in ['0','1']:
        z=[x for x in a if x['slot']==s]
        eligible=[x for x in z if yes(x,'owner_visible') and yes(x,'distractor_visible')]
        owners=sum(yes(x,'owner_wins') for x in z); rivals=sum(yes(x,'distractor_wins') for x in z)
        v[s]=dict(n_notes=len(z),owner_visible=sum(yes(x,'owner_visible') for x in z),rival_visible=sum(yes(x,'distractor_visible') for x in z),
            contested=len(eligible),owner_wins=owners,rival_wins=rivals,ties=len(z)-owners-rivals,
            contested_owner_wins=sum(yes(x,'owner_wins') for x in eligible),
            mean_owner_mass=mean(z,'owner_mass'),mean_rival_mass=mean(z,'distractor_mass'),
            mean_owner_gap_tokens=float(np.mean([int(x['owner_gap']) for x in z if x['owner_gap']!=''])) if any(x['owner_gap']!='' for x in z) else None,
            owner_win_frame_bootstrap95=bootstrap_frame(z,lambda x:yes(x,'owner_wins')),
            n_nearest_prior_is_owner=sum(x['nearest_prior']==x['owner'] for x in z),
            n_nearest_prior_is_rival=sum(x['nearest_prior']==x['distractor'] for x in z),
            owner_wins_by_frame={f:sum(yes(x,'owner_wins') for x in z if x['frame']==f) for f in sorted({x['frame'] for x in z})})
    key={x:mean(k,x) for x in ('key_swap_first','key_swap_second','key_swap_both')}
    key.update(donorward_queries=sum(float(x['key_swap_both'])>1e-6 for x in k),
        donor_preferred_before=sum(yes(x,'donor_preferred_before') for x in k),
        donor_preferred_after=sum(yes(x,'donor_preferred_after') for x in k),
        mean_total_shift_frame_bootstrap95=bootstrap_frame(k,lambda x:float(x['key_swap_both'])),
        by_requested_slot={s:{col:mean([x for x in k if x['target_slot']==s],col) for col in ('key_swap_first','key_swap_second','key_swap_both')} for s in ('0','1')})
    return dict(name_attention=v,fixed_query_keys=key,
                digit_attention_both=notes_both(w,'target_rank_win'),
                digit_attention_correct=sum(yes(x,'target_rank_win') for x in w),
                exact_greedy_both=notes_both(g,'exact_correct'),
                exact_greedy_correct=sum(yes(x,'exact_correct') for x in g),
                forced_next_digit_both=notes_both(w,'forced_next_digit_correct'),
                forced_next_digit_correct=sum(yes(x,'forced_next_digit_correct') for x in w))
def summary(path):
    ar=load(path,'01_name_attention.csv'); kr=load(path,'02_fixed_query_digit_keys.csv')
    wr=load(path,'03_digit_attention.csv');gr=load(path,'04_greedy_accuracy.csv')
    assert all(len(x)==512 for x in [ar,kr,wr,gr])
    overall={}; decisions={}
    outD={}
    for l in ['en','bg']:
        overall[l]={}
        for c in 'ABCD':
            match=lambda x:[t for t in x if t['lang']==l and t['condition']==c]
            a,k,w,g=map(match,(ar,kr,wr,gr))
            assert all(len(y)==64 for y in (a,k,w,g))
            overall[l][c]=groupq(a,k,w,g)
        C=overall[l]['C']['name_attention']['0']
        assert C['contested']==32 and C['n_nearest_prior_is_rival']==32
        win,riv=C['owner_wins'],C['rival_wins']
        decisions[l]=('attachment over nearest-preceding' if win>=24 else 'nearest-preceding proximity' if win<=8 and riv>=24 else 'mixed')
        identity=lambda x:(x['frame'],x['order'],x['digit_order'])
        A={identity(x):x for x in ar if x['lang']==l and x['condition']=='A' and x['slot']=='0'}
        D={identity(x):x for x in ar if x['lang']==l and x['condition']=='D' and x['slot']=='0'}
        assert A.keys()==D.keys() and len(A)==32
        dd=[{'frame':k[0],'distance_delta':int(D[k]['owner_gap'])-int(A[k]['owner_gap']),
               'mass_delta':float(D[k]['owner_mass'])-float(A[k]['owner_mass'])} for k in sorted(A)]
        d=[r['mass_delta'] for r in dd]; gap=[r['distance_delta'] for r in dd]
        outD[l]=dict(n=32,mean_paired_mass_delta=float(np.mean(d)),mean_paired_token_gap_delta=float(np.mean(gap)),
                     n_mass_dropped=sum(x<0 for x in d),bootstrap95=bootstrap_frame(dd,lambda x:x['mass_delta']),
                     corr_of_paired_changes=float(np.corrcoef(d,gap)[0,1]) if min(np.std(d),np.std(gap))>0 else None)
    return dict(total_notes=256,total_prompts=512,readouts=overall,preregistered_C_verdict=decisions,paired_A_Baseline_vs_D_gap=outD)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('results',type=Path);a=p.parse_args()
    result=summary(a.results)
    (a.results/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
