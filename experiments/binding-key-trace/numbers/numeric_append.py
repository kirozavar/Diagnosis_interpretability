import csv,json,collections
from pathlib import Path
src=Path(__file__).with_name('results')
s=json.loads((src/'summary.json').read_text())
raw=list(csv.DictReader((src/'per_arm.csv').open()))
counts=collections.Counter()
def rows(lang,cs,pos,condition):
    return [r for r in raw if r['lang']==lang and r['contrast'] in cs and int(r['position'])==pos and r['condition']==condition]
def donor(rs):
    return f"{sum(x['rival_digit']!='' and x['top_among_0_to_9']==x['rival_digit'] for x in rs)}/{len(rs)}"
def correct(rs):
    return f"{sum(x['top_among_0_to_9']==x['target_digit'] for x in rs)}/{len(rs)}"
def bias(rs):
    c=collections.Counter(int(r['top_among_0_to_9']) for r in rs)
    return ', '.join(f'{d} × {c[d]}' for d in sorted(c))
S=('2-8','3-9','5-6')
for l in ['en','bg']:
    assert len(rows(l,S,1,'graft_joint'))==24
    assert len(rows(l,('14-41','14-17'),2,'graft_joint'))==16
    g=[x for x in s['baseline'] if x['lang']==l]
    assert len(g)==20
    counts[l]=sum(sum(r['greedy_exact_correct']) for r in g)
print(f"Unpatched exact greedy amount+unit: **{counts['en']}/40 EN and {counts['bg']}/40 BG**.\n")
print('| Test | English | Bulgarian |\n|---|---:|---:|')
for cs,pos,label in [(S,1,'2/8, 3/9, 5/6: donor digit after joint graft'),
                    (('14-41',),1,'14/41: donor digit at position 1 after joint graft'),
                    (('14-41',),2,'14/41: donor digit at position 2 after joint graft'),
                    (('14-17',),2,'14/17: donor digit at position 2, same prefix 1'),
                    (('14-17',),1,'14/17: first digit remains 1 after joint graft')]:
    p=correct if 'remains' in label else donor
    print('|',label,'|',p(rows('en',cs,pos,'graft_joint')),'|',p(rows('bg',cs,pos,'graft_joint')),'|')
print()
print('**Position-specific edge block.** Among the two-digit arms:')
print()
print('| Top digit still correct | English | Bulgarian |\n|---|---:|---:|')
for pos in (1,2):
    for cond,k in [('block_joint_matching_position','matching source digit'),('block_joint_other_source_position','other source digit')]:
        cs=('14-41','14-17')
        print(f'| Position {pos}, block {k} | {correct(rows("en",cs,pos,cond))} | {correct(rows("bg",cs,pos,cond))} |')
print()
print('**Blocked-model bias.** In the prior 4-vs-7 replication, blocking the two direct edges made all 24 arms in each language prefer 4 over 7. That was a two-candidate comparison, not proof that 4 was the unrestricted favorite. In the new probes, here are the highest-logit digits out of all ten after masking the dominant heads\' access to every source digit in the amount:')
print()
print('| Blocked prompt group | English | Bulgarian |\n|---|---|---|')
for label,cs,pos,mode in [('Single-digit amounts',S,1,'block_joint_matching_position'),
    ('Two-digit, first answer position',('14-41','14-17'),1,'block_joint_both_source_digits'),
    ('Two-digit, second answer position',('14-41','14-17'),2,'block_joint_both_source_digits')]:
    print(f'| {label} | {bias(rows("en",cs,pos,mode))} | {bias(rows("bg",cs,pos,mode))} |')
print()
print('The fallback depends on the note and answer prefix. These tests extend the copy mechanism beyond 4/7 and identify a position-matched input edge at each digit. The patched outcomes are token-level and do not establish end-to-end autoregressive copying of arbitrary numbers.')
