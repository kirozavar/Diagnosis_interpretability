"""Generate the steering report from validated CSV/JSON artifacts."""
import argparse,csv,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('dest',type=Path);a=p.parse_args()
q=a.root
def rr(p):return list(csv.DictReader(open(p)))
t={(r['cohort'],r['lang'],r['condition'],float(r['l9h2']),float(r['l12h1'])):r for r in rr(q/'analysis/summary.csv')}
s={(r['lang'],float(r['gain9']),float(r['gain12'])):r for r in rr(q/'single/results/exact_summary.csv')}
f={(r['cohort'],r['lang'],r['condition'],float(r['l9h2']),float(r['l12h1'])):r for r in rr(q/'frozen_analysis/summary.csv')}
raw_f=rr(q/'frozen/per_prompt.csv')
audit=json.loads((q/'two/audit.json').read_text())
arch=json.loads((q/'analysis/archival_audit.json').read_text())
langs=('en','bg')
gs=(1.,1.5,2.,3.); hs=(1.,.5,0.)
gstr=lambda x:f'{x:g}'
def tr(k):return "'"+k.replace('P','C′')+"'" if k=='P' else k
def row(lookup,co,lang,c,g,h,k='both_correct'):return int(lookup[(co,lang,c,g,h)][k])
def paired(co,c,g,h,k='both_correct'):return '/'.join(str(row(t,co,l,c,g,h,k)) for l in langs)
def single(g,h):return '/'.join(s[l,g,h]['correct'] for l in langs)
C=[(g,h,l,int(t['factorial',l,'C',g,h]['both_correct'])) for g in gs for h in hs for l in langs]
maxC=max(i[-1] for i in C)
qual=any(all(row(t,'factorial',l,'C',g,h)>8 and int(s[l,g,h]['correct'])==24 for l in langs) for g in gs for h in hs)
p1=['# Non-oracle head gains for extracting drug duration','',
    f"**Result:** {'At least one prescribed setting exceeded the independent-guess count in both languages and preserved copying.' if qual else 'Uniform gain did not produce a bilingual mechanism-based fix.'} Best factorial C count in either language: {maxC}/32. The independent fair two-candidate guess reference is 8/32 both-query successes. Reported counts are on the tested templates, not an unrestricted-language chance model.",'',
    '## Intervention and evaluation','',
    'Base Gemma 3 270M, FP32 ONNX, zero-based L9H2 and L12H1. For the primary sweep, multiply the selected attention head’s weighted value vector before W_O at the answer-space token. Post-attention RMSNorm is otherwise native, so it can also rescale the branch. All other heads and positions are untouched at the intervention hook. Apply the same gains to every prompt. The intervention uses neither the answer nor the true drug/digit labels. Start greedy decoding from the raw query ending at the colon; apply the gains only if the model emits a standalone answer space, and do not steer subsequent positions. A teacher-forced-space digit margin is a separate diagnostic.', '',
    f"{audit['inputs']} two-drug prompts: 192 factorial notes (A, C, C′ with the same trailing heparin sentence) plus the original 128 A/C notes without the suffix, queried for each drug. English and Bulgarian each contribute 32 notes per template/cell. 48 archived copying prompts, 24 per language, are scored separately. The factorial and original versions share note frames and are not independent replications. Success on a two-drug note requires an unrestricted greedy response with correct number and unit for both queries. Baseline original correctness agrees with {arch['same_clean_labels']} archived labels; raw output agrees for {arch['same_output_strings']} of those prompts. The shared KV-cache and full-forward diagnostic digit logits agreed within {audit['space_cache_logit_max_abs_difference']:.2g}.",
    '', '## Full primary sweep', '', 'Each A, C, C′, or original cell is **English/Bulgarian counts, each out of 32**. Copying is **English/Bulgarian, each out of 24**. The starred setting is unmodified.', '',
    '| L9H2 | L12H1 | A | C | C′ | Original A | Original C | Single-drug copying |','|---:|---:|---:|---:|---:|---:|---:|---:|']
for h in hs:
    for g in gs:
        p1.append(f"| {gstr(g)} | {gstr(h)}{'*' if g==h==1 else ''} | {paired('factorial','A',g,h)} | {paired('factorial','C',g,h)} | {paired('factorial','P',g,h)} | {paired('original','A',g,h)} | {paired('original','C',g,h)} | {single(g,h)} |")
p1+=['','## Why margins are not answers','',
      'The first-slot-favoring score is (first-query target-minus-rival margin − second-query target-minus-rival margin)/2. The query-dependent separation is the sum of those two target-signed margins. Both quantities can move independently. Counterfactual output transplant in the prior experiment used the difference between queries. Multiplying an entire head also scales whatever is shared between the queries, so the two interventions need not agree.',
      '','| C cohort | Language | Gains L9/L12 | First-query margin | Second-query margin | First duration emitted to both queries |','|---|---|---:|---:|---:|---:|']
for co in ('factorial','original'):
    for l in langs:
        for g,h in ((1.,1.),(3.,1.),(1.,.5),(3.,.5),(3.,0.)):
            u=t[co,l,'C',g,h]
            p1.append(f"| {co} | {l.upper()} | {gstr(g)}/{gstr(h)} | {float(u['mean_first_margin']):+.3f} | {float(u['mean_second_margin']):+.3f} | {u['first_digit_for_both']}/32 |")
p1+=['','The per-note paired gains, losses and eight-frame bootstrap intervals are in the analysis files. These are exploratory across this archived wording set, not adjusted for gain selection or multiple comparisons.',
      '', '## Normalization sensitivity check','',
      'I repeated C and the copying controls at L9H2 gains 1/3 and L12H1 gains 1/0.5. This time I changed only the selected head’s additive residual write, using its native attention-branch RMS gain, instead of re-normalizing the scaled branch. Same decoding, no oracle.',
      '', '| L9H2 | L12H1 | Factorial C (EN/BG, out of 32) | Original C (EN/BG, out of 32) | Copying (EN/BG, out of 24) |','|---:|---:|---:|---:|---:|']
for h in (1.,.5):
    for g in (1.,3.):
        x=['/'.join(str(row(f,co,l,'C',g,h)) for l in langs) for co in ('factorial','original')]
        copy='/'.join(str(sum(r['lang']==l and r['cohort']=='single' and float(r['l9h2'])==g and float(r['l12h1'])==h and r['greedy_exact']=='True' for r in raw_f)) for l in langs)
        p1.append(f"| {gstr(g)} | {gstr(h)} | {x[0]} | {x[1]} | {copy} |")
a.dest.write_text('\n'.join(p1)+'\n')
