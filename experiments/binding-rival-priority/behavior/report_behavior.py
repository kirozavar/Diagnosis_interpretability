"""Write a paired answer/rank table and note-frame uncertainty summary."""
import argparse,csv,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('results',type=Path);a=p.parse_args()
s=json.loads((a.results/'summary.json').read_text())
raw=list(csv.DictReader((a.results/'per_prompt.csv').open()))
u={}
for r in raw:
    k=(r['lang'],r['mode'],r['note_id'])
    p=u.setdefault(k,dict(answers=[],ranks=[],frame=r['template']))
    p['answers'].append(r['greedy_exact']=='True')
    p['ranks'].append(r['rank_win']=='True')
rng=np.random.default_rng(20261203)
interp=[]
for lang in ['en','bg']:
    notes=[k[2] for k in u if k[:2]==(lang,'clean')]
    frames=sorted({u[lang,'clean',n]['frame'] for n in notes})
    assert len(notes)==32 and len(frames)==8
    for mode in s['modes']:
        q={}
        for metric in ['answers','ranks']:
            vals=np.array([np.mean([all(u[lang,mode,n][metric])-all(u[lang,'clean',n][metric]) for n in notes if u[lang,mode,n]['frame']==f])
                           for f in frames])
            q[metric]=dict(mean=float(vals.mean()),interval=np.quantile(rng.choice(vals,size=(30000,len(vals)),replace=True).mean(1),[.025,.975]).tolist(),
                           n_frames_positive=int((vals>0).sum()),n_frames_negative=int((vals<0).sum()))
        interp.append(dict(lang=lang,mode=mode,**q))
(a.results/'frame_block_bootstrap.json').write_text(json.dumps(interp,indent=2))
L=['# Does removing the rival rescue actual answers?','',
   'The original synthetic C prompts (32 notes per language, both drug queries) are unchanged; only the focal first digit’s user-specified rival write at L10H3 is manipulated. The model generates freely from the actual answer label with the same intervention active at every decoding step. An exact answer must match the requested amount and unit. Both ranks means L11H2 attends more to the requested digit than the other digit for both queries. Gold annotations select the rival span; this is a causal diagnostic, not deployable extraction.',
   '',
   '| Language | Arm | Both L11H2 ranks | Both greedy answers | Correct queries: first / second drug | Mean read-log-ratio shift | Mean final margin shift |',
   '|---|---|---:|---:|---:|---:|---:|']
for lang,mode_rows in s['summary'].items():
    for k,r in mode_rows.items():
        L.append(f'| {lang} | {k} | {r["both_ranks"]}/32 | {r["both_greedy_exact"]}/32 | {r["correct_queries_by_requested_slot"][0]}/32 / {r["correct_queries_by_requested_slot"][1]}/32 | {r["delta_attention_score_log_ratio"]:+.3f} | {r["delta_final_margin"]:+.3f} |')
L+=['','The score arm masks the specified attention logits before softmax, redistributing probability. The value arm zeros only those tokens’ weight in the value sum after softmax, preserving all other weights. The control hard-masks an equal count of nearby tokens outside either name and the source digits; it is not attention-mass- or semantics-matched. The attention log ratio is exactly the raw L11H2 pre-softmax difference for two visible digits. The final logit margin is restricted to their two token IDs after the conventional answer space. Neither is the same as free generation.',
    '',
    'The greedy implementation uses a causal earlier-logit shortcut and checks it against true unextended forward passes. Clean generated strings and digit-rank signs match archived C. The behavioral endpoint is separate from the note-name-swap L11 key score from the preceding study. `frame_block_bootstrap.json` reports descriptive wording-frame-cluster bootstrap intervals over eight templates; exact arithmetic counts, not the bootstrap, are primary.']
(a.results/'REPORT.md').write_text('\n'.join(L)+'\n')
