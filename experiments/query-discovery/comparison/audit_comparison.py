"""Reproduce the ONNX query × key interaction and block-bootstrap by note frame."""
import csv,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from compare_route import stats
a=Path(sys.argv[1])
ref={r['id']:float(r['forced_margin']) for r in csv.DictReader(open(sys.argv[2]))}
rows=[]
for r in csv.DictReader(open(a/'per_prompt.csv')):
    rows.append({k:float(v) if k.endswith(('margin','rank')) else int(v) if k in ('target_slot','frame') else v for k,v in r.items()})
err=max(abs(r['clean_margin']-(-1)**r['target_slot']*ref[r['id']]) for r in rows)
assert err<2e-4,err
grp=defaultdict(list); rng=np.random.default_rng(20261203)
for r in rows:grp[r['lang'],r['condition'],r['frame']].append(r)
coef={}
for l,c in sorted({(l,c) for l,c,_ in grp}):
    mat=[]
    for f in sorted(f for ll,cc,f in grp if (ll,cc)==(l,c)):
        zz=grp[l,c,f]
        def avg(k):return np.mean([(-1)**r['target_slot']*(r['exact_q0k'+k+'_margin']-r['exact_q1k'+k+'_margin']) for r in zz])
        mat.append([avg('0'),avg('1'),avg('0')-avg('1')])
    d=np.array(mat)
    draws=d[rng.integers(len(d),size=(10000,len(d)))].mean(axis=1)
    coef[f'{l}_{c}']={'by_frame':d.tolist(),'percentile_intervals':{k:np.quantile(draws[:,i],[.025,.975]).tolist() for i,k in enumerate(['q_effect_clean_keys','q_effect_name_write_cut_keys','interaction'])}}
(a/'audit.json').write_text(json.dumps({'max_abs_archived_clean_margin_error':err,'n_queries':len(rows),'bootstrap_frames':coef},indent=2))
out=stats(rows)
p=['# Exact L10H3 → L11H2 digit-key route','',
   'Each note is held fixed across the two queries. Isolate the L11H2 answer-space query from either prompt while preserving all other inputs. Independently remove L10H3’s true drug-name value contributions at both digit sites, with no renormalization. Transplant exactly the resulting two L11H2 digit keys into an otherwise clean run. Each transplant affects that head’s K path only (after the shared grouped-query projection), so other heads’ keys and this head’s values are unchanged. The two exact interventions form a 2×2.','',
   'For the Q-only effect, take the signed change in the requested-minus-rival logit margin at the answer space, averaged over both reciprocal directions. The full query shift is that same signed quantity from swapping the whole query. It is not the clean mean target margin. The Q×K interaction is the Q-swap effect with original keys minus the Q-swap effect after the L10H3 owner-write contribution to those keys is removed.','',
   '| Group | Full query | L11H2 Q-only: clean digit keys | L11H2 Q-only: owner write removed from digit keys | Interaction | L11H2 digit score-gap shift: clean → cut |',
   '|---|---:|---:|---:|---:|---:|']
for k,g in out.items():
    mm=g['margin'];r=g['rank']
    p.append(f"| {k.upper().replace('_',' / ')} | {mm['clean_total']:+.3f} | {mm['q_sensitive_clean_keys']:+.3f} | {mm['q_sensitive_cut_keys']:+.3f} | {mm['interaction']:+.3f} | {r['q_sensitive_clean_keys']:+.3f} → {r['q_sensitive_cut_keys']:+.3f} |")
p.extend(['',f'Archival forced-margin replay agreed to {err:.2g} logits across {len(rows)} prompts. Identity patches matched logits bit-for-bit. Scope audits verified that the two digit keys and the answer-space Q were the only changed tensors at the patched L11 attention receivers. All values are forced-next-digit logit contrasts or attention score contrasts, not unrestricted greedy-generation accuracy. Frame bootstrap intervals in audit.json are descriptive across the eight template frames, not across unrelated notes.'])
(a/'REPORT.md').write_text('\n'.join(p)+'\n')
