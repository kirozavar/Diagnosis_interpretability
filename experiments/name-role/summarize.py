"""Summarize within-recipient donor contrasts and eligible cue reads."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
def read(p):return list(csv.DictReader(open(p)))
def write(p,z):
    if not z:return
    with p.open('w') as f:w=csv.DictWriter(f,fieldnames=z[0]);w.writeheader();w.writerows(z)
def main(a):
    rows=read(a.run/'sweep.csv')
    dg=defaultdict(dict)
    for r in rows:dg[r['lang'],int(r['layer']),r['a_id']][r['donor_role']]=r
    p=[]
    for (lg,l,i),v in dg.items():
        assert set(v)=={'owner','rival'}
        o,r=v['owner'],v['rival']
        p.append(dict(lang=lg,layer=l,a_id=i,owner_donor=o['donor_note_id'],rival_donor=r['donor_note_id'],frame=int(o['frame']),
                      writer_owner_delta=float(o['writer_only_delta']),writer_rival_delta=float(r['writer_only_delta']),
                      writer_owner_minus_rival=float(o['writer_only_delta'])-float(r['writer_only_delta']),
                      whole_owner_minus_rival=float(o['all_paths_delta'])-float(r['all_paths_delta'])))
    groups=defaultdict(list)
    for r in p:groups[r['lang'],r['layer']].append(r)
    res=[];rng=np.random.default_rng(20261203)
    for (lg,l),z in sorted(groups.items()):
        gg=defaultdict(list)
        for t in z:gg[t['frame']].append(t['writer_owner_minus_rival'])
        mm=np.array([np.mean(v) for _,v in sorted(gg.items())])
        draws=mm[rng.integers(len(mm),size=(10000,len(mm)))].mean(1)
        low,high=np.quantile(draws,[.025,.975])
        res.append(dict(lang=lg,layer=l,n=len(z),writer_owner_delta=np.mean([t['writer_owner_delta'] for t in z]),
                        writer_rival_delta=np.mean([t['writer_rival_delta'] for t in z]),writer_owner_minus_rival=np.mean(mm),
                        detail_frame_means=';'.join(f'{v:+.6f}' for v in mm),pos_frames=int((mm>0).sum()),
                        frame_ci_low=float(low),frame_ci_high=float(high),whole_owner_minus_rival=np.mean([t['whole_owner_minus_rival'] for t in z])))
    a.out.mkdir(parents=True,exist_ok=True)
    write(a.out/'paired.csv',p);write(a.out/'curve.csv',res)
    att=read(a.run/'attention.csv');zz=defaultdict(list)
    for t in att:zz[t['lang'],t['destination'],int(t['layer']),int(t['head']),t['role_token']].append(t)
    rr=[]
    for (l,dest,lx,h,kind),v in sorted(zz.items()):
        note=defaultdict(list)
        for r in v:note[r['note_id']].append(r)
        visible=[sum(float(t['attention_mass']) for t in t0) for t0 in note.values() if any(int(r['n_visible'])>0 for r in t0)]
        rr.append(dict(lang=l,destination=dest,layer=lx,head=h,category=kind,n_notes=len(note),visible_notes=len(visible),
                       mean_mass_when_visible=np.mean(visible) if visible else 0.,
                       mean_mass_all=np.mean([sum(float(t['attention_mass']) for t in t0) for t0 in note.values()])))
    write(a.out/'attention_summary.csv',rr)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('out',type=Path);main(p.parse_args())
