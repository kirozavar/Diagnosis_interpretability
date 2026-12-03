"""Assemble exact archived benchmark prompts and a fixed bilingual few-shot prefix."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import zipfile

INTRO={
'en':'Task: Report only how long the specified medicine was taken in the note. Answer with a number and time unit. If that medicine has no recorded duration, write NONE. Ignore how long symptoms lasted.\n\n',
'bg':'Задача: От извлечението посочи само продължителността на приема на посоченото лекарство. Отговори с число и мерна единица. Ако няма данни за приема му, напиши NONE. Не използвай продължителността на симптомите.\n\n',
}
LABELS={'en':('Note: ','\nMedicine: ','\nDuration:'),'bg':('Извлечение: ','\nЛекарство: ','\nПродължителност:')}
DEMOS={
'en':[
    dict(note='Nine days of dexpanthenol use had elapsed when it was stopped. Use of calcium carbonate spanned two days.',drug='calcium carbonate',answer='2 days',role='target_second',entities=['dexpanthenol','calcium carbonate']),
    dict(note='The recorded six-week treatment consists of ferrous gluconate; zinc sulfate was used over three days.',drug='ferrous gluconate',answer='6 weeks',role='target_first',entities=['ferrous gluconate','zinc sulfate']),
    dict(note='Sodium alginate remains on the treatment list. The onset of nausea was five days before this visit.',drug='sodium alginate',answer='NONE',role='absent_with_symptom_time',entities=['sodium alginate']),
],
'bg':[
    dict(note='До спирането на декспантенол са минали девет дни от началото на употребата му. Използването на калциев карбонат е продължило два дни.',drug='калциев карбонат',answer='2 дни',role='target_second',entities=['декспантенол','калциев карбонат']),
    dict(note='Шестседмичното лечение в документа е с железен глюконат; цинков сулфат е използван в течение на три дни.',drug='железен глюконат',answer='6 седмици',role='target_first',entities=['железен глюконат','цинков сулфат']),
    dict(note='Натриев алгинат фигурира сред текущите лекарства. Гаденето е започнало пет дни преди този преглед.',drug='натриев алгинат',answer='NONE',role='absent_with_symptom_time',entities=['натриев алгинат']),
],
}

PLURALS={'en':{'day':'days','hour':'hours','week':'weeks','month':'months'},
         'bg':{'day':'дни','hour':'часа','week':'седмици','month':'месеца'}}
SINGULAR={'en':{'day':'day','hour':'hour','week':'week','month':'month'},
          'bg':{'day':'ден','hour':'час','week':'седмица','month':'месец'}}

def dest(p,v):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    tmp.replace(p)

def block(lang,note,drug):
    label,med,suffix=LABELS[lang]
    return label+note+med+drug+suffix

def entry(*,lang,note,drug,amount,unit,condition,cohort,family,template,target_slot,source_note_id,source_id,**extra):
    zero=INTRO[lang]+block(lang,note,drug)
    return dict(lang=lang,note=note,drug=drug,amount=amount,unit=unit,condition=condition,cohort=cohort,
                family=family,template=template,target_slot=target_slot,source_note_id=source_note_id,
                note_id=f'{cohort}:{source_note_id}',source_id=source_id,zero_prompt=zero,**extra)

def dual(path,cohort,conditions):
    src=[r for r in json.loads(path.read_text(encoding='utf-8')) if r['condition'] in conditions]
    out=[]
    for r in src:
        c=r['condition']
        f=('clause' if r['template']<4 else 'ordinal') if c=='C' else {'A':'local','P':'owner_nearest','Q':'third_nearest'}[c]
        row=entry(lang=r['lang'],note=r['note'],drug=r['drug'],amount=r['amounts'][r['target_slot']],unit='day',
                  condition=c,cohort=cohort,family=f,template=r['template'],target_slot=r['target_slot'],
                  source_note_id=r['note_id'],source_id=r['id'],query=r['query'],amounts=r['amounts'],
                  contrast_rival_amount=r['amounts'][1-r['target_slot']],order=r['order'],digit_order=r['digit_order'])
        assert row['zero_prompt']==r['text'][:-1] and r['text'].endswith(': '),(r['id'],row['zero_prompt'],r['text'])
        out.append(row)
    for l in ('en','bg'):
        for c in conditions:
            x=[r for r in out if (r['lang'],r['condition'])==(l,c)]
            assert len(x)==64 and len({r['note_id'] for r in x})==32
            assert Counter(r['target_slot'] for r in x)=={0:32,1:32}
            assert Counter(r['amount'] for r in x)=={4:32,7:32}
            assert Counter((r['order'],r['digit_order']) for r in x)=={(o,d):16 for o in (0,1) for d in (0,1)}
            if c=='C':
                assert Counter(r['family'] for r in x)=={'clause':32,'ordinal':32}
    return out

def singles(behavior_zip):
    with zipfile.ZipFile(behavior_zip) as z:
        cases=[json.loads(line) for line in z.read('cases.jsonl').decode().splitlines() if line.strip()]
        gold={(r['case_id'],r['lang']):r for r in json.loads(z.read('gold.json'))}
    out=[]
    for r in cases:
        g=gold[r['case_id'],r['lang']]
        for condition,variant,amount,unit in [('single_explicit','text',g['amount'],g['unit']),('single_none','edited_text',None,None)]:
            answer='NONE' if amount is None else f'{amount} {unit}'+('s' if amount!=1 else '')
            assert answer==g['expected_full' if amount is not None else 'expected_deleted']
            note=r[variant]
            assert g['target_drug'] in note
            out.append(entry(lang=r['lang'],note=note,drug=g['target_drug'],amount=amount,unit=unit,
                             condition=condition,cohort='single_archive',family='explicit' if amount is not None else 'deleted',
                             template=r['case_id'],target_slot=0,
                             source_note_id=f"{r['lang']}-{r['case_id']}-{variant}",source_id=f"{r['lang']}-{r['case_id']}-{variant}",
                             prior_split=g['split'],pair_id=f"{r['lang']}:{r['case_id']}",query=0,
                             amounts=[] if amount is None else [amount],contrast_rival_amount=None))
    assert Counter((r['lang'],r['condition']) for r in out)=={(l,c):20 for l in ('en','bg') for c in ('single_explicit','single_none')}
    return out

def fresh(source):
    archive=json.loads((source/'results'/'summary.json').read_text())
    observed={(r['lang'],r['case_id']):r for r in archive['cases']}
    out=[]
    with (source/'fresh_pairs.tsv').open(encoding='utf-8') as f:
        templates=list(csv.DictReader(f,delimiter='\t'))
    for lang in ('en','bg'):
        for i,t in enumerate(templates):
            old=observed[lang,t['id']]
            assert all(old['greedy_exact_correct'])
            for j,amount in enumerate(old['amounts']):
                note=t['note_'+lang].format(n=amount)
                out.append(entry(lang=lang,note=note,drug=t['drug_'+lang],amount=amount,unit=t['unit'],
                                 condition='single_explicit',cohort='single_fresh',family='explicit',
                                 template=i,target_slot=0,source_note_id=f"{lang}-{t['id']}-{amount}",
                                 source_id=f"{lang}-{t['id']}-{amount}",archived_clean=old['greedy_output'][j],
                                 pair_id=f"{lang}:{t['id']}",query=0,amounts=[amount],contrast_rival_amount=None))
    assert Counter(r['lang'] for r in out)=={'en':24,'bg':24}
    return out

def expand(bases,demos):
    out=[]
    for r in bases:
        l=r['lang']
        exes=demos[l]
        for x in exes:
            assert x['note'] not in r['zero_prompt'] and all(z not in r['note'].casefold() for z in x.get('entities',[x['drug']])),(x,r)
        pre=''.join(block(l,x['note'],x['drug'])+' '+x['answer']+'\n\n' for x in exes)
        for shot in (0,len(exes)):
            p=r['zero_prompt'] if not shot else INTRO[l]+pre+r['zero_prompt'][len(INTRO[l]):]
            assert p.endswith(LABELS[l][-1])
            assert p.count(r['note'])==1
            q={k:v for k,v in r.items() if k!='zero_prompt'}
            amount,unit=q['amount'],q['unit']
            expected='NONE' if amount is None else f'{amount} {unit}'
            local='NONE' if amount is None else f"{amount} {(SINGULAR if amount==1 else PLURALS)[l][unit]}"
            out.append(dict(**q,id=f"{r['cohort']}:{r['source_id']}:{shot}",shot=shot,shot_mode='few_shot' if shot else 'zero_shot',
                            prompt=p,text=p,expected=expected,expected_surface=local,
                            expected_amount=amount,expected_unit=unit,expected_none=amount is None))
    assert len(out)==len({r['id'] for r in out})==2*len(bases)
    return out

def counts(out):
    groups=[]
    for key in sorted({tuple(r[k] for k in ('cohort','lang','condition','family','shot')) for r in out}):
        rr=[r for r in out if tuple(r[k] for k in ('cohort','lang','condition','family','shot'))==key]
        groups.append(dict(**dict(zip(('cohort','lang','condition','family','shot'),key)),
                           n_notes=len({r['note_id'] for r in rr}),n_prompts=len(rr),
                           target_slots=dict(Counter(r['target_slot'] for r in rr)),amounts=dict(Counter(str(r['amount']) for r in rr))))
    return groups

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--factorial',type=Path,default=Path('scale-binding/data/factorial_source.json'))
    p.add_argument('--shortcuts',type=Path,default=Path('binding-shortcuts/data/inputs.json'))
    p.add_argument('--behavior-zip',type=Path,default=Path('behavior-delivery/Duration_Behavior_and_Patching.zip'))
    p.add_argument('--fresh',type=Path,default=Path('binding-replication'))
    p.add_argument('--out',type=Path,default=Path(__file__).parent)
    p.add_argument('--partial',action='store_true',help='write only the verified original/single cohorts')
    a=p.parse_args()
    bases=dual(a.shortcuts,'original',('A','C'))+singles(a.behavior_zip)
    optional=fresh(a.fresh)
    if a.partial:
        assert len(bases)==336
    else:
        bases=dual(a.factorial,'factorial',('A','C','P','Q'))+bases
        assert len(bases)==848
    a.out.mkdir(parents=True,exist_ok=True)
    rr=expand(bases,DEMOS); fw=expand(optional,DEMOS)
    dest(a.out/('inputs_partial.json' if a.partial else 'inputs.json'),rr)
    dest(a.out/'optional_fresh_single.json',fw)
    dest(a.out/('audit_partial.json' if a.partial else 'audit.json'),dict(n_prompts=len(rr),n_zero=len(rr)//2,n_few=len(rr)//2,
        contains_factorial=not a.partial,optional_fresh_n_prompts=len(fw),demo_count=3,demos=DEMOS,counts=counts(rr),
        expected_format='amount integer and canonical singular unit, or NONE',rule='Greedy from exact prompt ending colon, no forced answer token'))
    print(len(rr),'prompts;',len(fw),'optional fresh positive-control prompts')

if __name__=='__main__':main()
