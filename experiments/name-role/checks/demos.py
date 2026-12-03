"""Audit exact frozen demos and clause first-duration outputs."""
import argparse,csv,json,re,collections,hashlib
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('scale-binding'));p.add_argument('--out',type=Path,default=Path('name-role/checks/demo_audit.json'));a=p.parse_args()
ip=a.root/'data/inputs.json'; gp=a.root/'behavior/gate/per_prompt.csv'
x={r['id']:r for r in json.loads(ip.read_text())}
src=list(csv.DictReader(gp.open()))
def demo_prefix(m):
    p=m['prompt']; note=m['note']; start=p.rfind(note); assert start>=0
    return p[:start].rsplit('\n\n',1)[0].split('\n\n',1)[-1].split('\n\n')
prefixes=collections.defaultdict(set)
for m in x.values():
    if m['shot']==3:prefixes[m['lang']].add(tuple(demo_prefix(m)))
assert set(prefixes)=={'en','bg'} and all(len(v)==1 and len(next(iter(v)))==3 for v in prefixes.values())
v=collections.defaultdict(list)
for r in src:
    m=x[r['id']]
    if m['condition']!='C' or m['family']!='clause':continue
    nums=re.findall(r'(?<!\d)[47](?!\d)',m['note']);assert sorted(nums)==['4','7'] and list(map(int,nums))==m['amounts']
    amount=float(r['parsed_amount']) if r['parsed_amount'] else None
    v[m['cohort'],m['lang'],m['shot']].append((int(nums[0]),amount,m['amount'],r['exact']=='True',m['note_id']))
results=[]
for (co,lang,shot),w in sorted(v.items()):
    pair=collections.defaultdict(list)
    for f,x,y,correct,n in w:pair[n].append(correct)
    assert all(len(q)==2 for q in pair.values())
    results.append(dict(cohort=co,lang=lang,shot=shot,queries=len(w),both_exact=sum(all(q) for q in pair.values()),
       first_duration=sum(x==f for f,x,y,c,n in w),second_duration=sum(x in (4,7) and x!=f for f,x,y,c,n in w),
       other_duration=sum(x is not None and x not in (4,7) for f,x,y,c,n in w),no_valid_amount=sum(x is None for f,x,y,c,n in w),
       requested_second=sum(y!=f for f,x,y,c,n in w),wrong_first_when_requested_second=sum(x==f and y!=f for f,x,y,c,n in w)))
a.out.write_text(json.dumps(dict(inputs_sha=hashlib.sha256(ip.read_bytes()).hexdigest(),gate_csv_sha=hashlib.sha256(gp.read_bytes()).hexdigest(),
 demo_text={l:next(iter(v)) for l,v in prefixes.items()},clause=results),ensure_ascii=False,indent=2))
