"""Generate the steering report after successful complete replay."""
import csv,json,sys
from pathlib import Path
p=Path(sys.argv[1])
audit=json.loads((p/'results/audit.json').read_text())
cross=json.loads((p/'analysis/cross_replay.json').read_text())
read=lambda f:list(csv.DictReader(open(f)))
rows=read(p/'analysis/summary_with_bias.csv')
q={(r['cohort'],r['lang'],r['condition'],float(r['l9h2'])):r for r in rows}
assert len(q)==60 and len(rows)==60 and all(r['n_notes']=='32' for r in rows)
ga=audit['gains'];langs=('en','bg')
def counts(co,c,g):
    return '/'.join(q[co,l,c,g]['both_correct'] for l in langs)
def cp(g):
    return '/'.join(str(cross['single'][f'{l}:{float(g)}']['correct']) for l in langs)
out=['# Query-centered L9H2 steering in Gemma 3 270M','',
    '**Result:** Centering rescued a subset of competitor cases that explicitly label the courses by order. It did not rescue a single new clause-based competitor case, even at 8×. Matched uniform gains did not rescue C. This is a causal improvement in use of a query signal, not a general drug–duration binding fix.','',
    '## Intervention','',
    'For a fixed note, query each distinct drug name visible in the note, compute its unmodified L9H2 answer-space vector, and average the vectors. On the actual query replace the head output with **mean + gain × (actual − mean)**. Gains 1×, 1.5×, 2× and 3× match the prior sweep; 5× and 8× are stress tests. Gain 1× is unmodified. L12H1 is unmodified throughout. The only patch is added to the 256-dimensional head result just before the attention output projection, at the naturally emitted standalone answer space. Native downstream normalization is retained.',
    '',
    'The name list is obtained by matching a fixed medication lexicon against the visible note text, not from duration labels or which drugs have durations. The factorial prompt includes the unqueried heparin mention, also included in this center. The no-suffix prompts have two names; the single-drug ones have one name and the centered vector is exactly zero. The lexicon is sufficient for these synthetic notes and is not a clinical medication recognizer.',
    '',
    f"The benchmark contains 320 two-drug notes, including 192 matched A/C/C′ notes with a trailing heparin mention and 128 original A/C notes without it. It also contains 48 single-drug copying controls. The 320 notes are queried for both drugs, for {audit['n_prompts']} scored prompts. Calibration used {audit['n_distinct_query_runs']} distinct (unmodified) query prompts. All variants keep the note and token length fixed. All {audit['native_space_count']} actual prompts emitted the standalone space without forcing a token. The unmodified arm reproduced {cross['clean_baseline_raw_replays']} previous generation token sequences exactly. The max cache versus uncached diagnostic two-digit logit error was {audit['max_cached_logit_error']:.2g}.",
    '',
    '## Unrestricted greedy exact accuracy','',
    'Each two-drug cell is English/Bulgarian, each count out of 32 notes, and requires exact answers for both queries. Copying is English/Bulgarian, each out of 24. A fair independent guess between the two digits on each query would average 8/32; this is a reference, not a significance test for structured templates.',
    '', '| Gain | A | C | C′ | Original A | Original C | Single-drug copying |','|---:|---:|---:|---:|---:|---:|---:|']
for g in ga:
    out.append(f"| {g:g}× | {counts('factorial','A',g)} | {counts('factorial','C',g)} | {counts('factorial','P',g)} | {counts('original','A',g)} | {counts('original','C',g)} | {cp(g)} |")
out+=['','## Competitor margins and first-slot bias','',
      'The margin is the requested minus rival digit logit at the common space. The second-query margin isolates the harder second-duration question. First-slot bias is half the first-query margin minus half the second-query margin. Query separation is the sum of those two target-signed margins. These are conditional indicators, not greedy accuracy.',
      '', '| Cohort | Language | Gain | Second-query margin | Query separation | First-slot bias | First duration emitted to both queries |','|---|---|---:|---:|---:|---:|---:|']
for co in ('factorial','original'):
    for l in langs:
        for g in ga:
            r=q[co,l,'C',g]
            out.append(f"| {co} | {l.upper()} | {g:g}× | {float(r['mean_second_margin']):+.3f} | {float(r['query_separation']):+.3f} | {float(r['first_slot_bias']):+.3f} | {r['first_digit_for_both']}/32 |")
sub={(r['cohort'],r['lang'],r['subtype'],float(r['gain'])):r for r in read(p/'analysis/subtypes.csv')}
control={(r['cohort'],r['lang'],float(r['l9h2'])):r for r in read(p/'uniform_analysis/summary.csv')}
out+=['','## Every new C success came from ordinal wording','',
      'Frames 0–3 describe a started/stopped-course relationship in clauses. Frames 4–7 use explicit sequence wording such as “course one” / “course two”. Both are C geometry, but only the latter gives an explicit slot cue. Each subgroup has 16 cases per language and cohort. Across all gains, no new clause note passed, and the two Bulgarian successes with the trailing sentence were already correct at baseline. Across the four C groups the clause second-query mean moves by +0.02 to +0.14 logits, while the ordinal mean moves by +0.66 to +1.28.',
      '', '| Cohort | Language | Clause: 1× → 8× | Ordinal: 1× → 8× | Uniform 8×, all C (out of 32) |',
      '|---|---|---:|---:|---:|']
for co in ('factorial','original'):
    for l in langs:
        terms=[' → '.join(sub[co,l,k,g]['both_correct'] for g in (1.,8.)) for k in ('clause','ordinal')]
        u=control[co,l,8.]['both_correct']
        out.append(f"| {co} | {l.upper()} | {terms[0]} | {terms[1]} | {u} |")
out+=['','Matched uniform 5× and 8× had 0/32 both-query successes in every C language/cohort cell. The centered intervention thus works differently from simply scaling the whole head by a large factor. Although the pooled 8× accuracy exceeds 8/32 in three C cells, the wording-frame bootstrap intervals on these selected cells still cross 25%. The paired gain intervals are positive in all four cells; do not infer general above-chance binding from a selected template mixture.',
      '',
      '**Interpretation:** L9H2 contains a query-dependent signal that Gemma can use when a note supplies clear course-order labels. That signal, even amplified in isolation, does not yield the correct owner in the clause-based competitor notes. This experiment separates limited inference-time recovery from the original goal of semantic binding.']
out+=['','Counts and generated token sequences are retained per prompt. Bootstrap intervals, computed over eight wording frames, are exploratory and are not adjusted for gain selection or multiple comparisons. The original and factorial cohorts share notes and are not independent replications.']
(p/'REPORT.md').write_text('\n'.join(out)+'\n')
