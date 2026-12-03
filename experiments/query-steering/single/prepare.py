"""Reconstruct the exact archived bilingual single-medicine unrestricted benchmark."""
import argparse
import ast
import csv
import json
from pathlib import Path
import zipfile


def original_prompt(path):
    with zipfile.ZipFile(path) as z:
        full=ast.parse(z.read('run_behavior.py'),filename='run_behavior.py')
    decl=next(n for n in full.body if isinstance(n,ast.FunctionDef) and n.name=='prompt')
    ns={}
    exec(compile(ast.Module(body=[decl],type_ignores=[]),'run_behavior.py','exec'),ns)
    return ns['prompt']


def run(source,behavior_zip,assets,out):
    summary=json.loads((source/'results'/'summary.json').read_text())
    assert len(summary['cases'])==24
    old={(r['lang'],r['case_id']):r for r in summary['cases']}
    prompt=original_prompt(behavior_zip)
    with (source/'fresh_pairs.tsv').open(encoding='utf-8') as f:
        templates=list(csv.DictReader(f,delimiter='\t'))
    cfg=json.loads((assets/'config.json').read_text())
    try:
        from tokenizers import Tokenizer
        tok=Tokenizer.from_file(str(assets/'tokenizer.json'))
    except ImportError:
        tok=None
    rows=[]
    for lang in ('en','bg'):
        for j,t in enumerate(templates):
            archive=old[lang,t['id']]
            assert archive['unit']==t['unit'] and archive['eligible'] and all(archive['greedy_exact_correct'])
            values=[4,7] if j%2==0 else [7,4]
            assert archive['amounts']==values
            for i,amount in enumerate(values):
                text=prompt(t['note_'+lang].format(n=amount),t['drug_'+lang],lang,False)
                assert text.endswith('Duration:' if lang=='en' else 'Продължителност:')
                raw_ids=None if tok is None else [cfg['bos_token_id'],*tok.encode(text,add_special_tokens=False).ids]
                other=7 if amount==4 else 4
                note_id=f"{lang}:{t['id']}:{amount}"
                ids=None
                digit_ids=None
                if raw_ids:
                    assert tok.decode([raw_ids[-1]],skip_special_tokens=False)==':'
                    assert archive['answer_position']==len(raw_ids)
                    p=archive['digit'];assert tok.decode([raw_ids[p]],skip_special_tokens=False)==str(amount)
                    space=tok.token_to_id('▁')
                    ids=[*raw_ids,space]
                    digit_ids=[tok.token_to_id(str(d)) for d in (amount,other)]
                    assert digit_ids[0]==raw_ids[p]
                rows.append(dict(id=note_id,note_id=note_id,case_id=t['id'],lang=lang,condition='single',
                                 amount=amount,unit=t['unit'],target_slot=0,amounts=[amount,other],digit_ids=digit_ids,
                                 target_drug=t['drug_'+lang],note=t['note_'+lang].format(n=amount),prompt=text,
                                 ids=ids,raw_prompt_ids=raw_ids,archived_greedy_output=archive['greedy_output'][i],
                                 archived_eligible=True,archived_source_digit_position=archive['digit'],
                                 archived_greedy_forced_space=False,last_ids_token_is_diagnostic_space=True))
    assert len(rows)==48 and len({r['id'] for r in rows})==48
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    data=dict(n_prompts=len(rows),clean_summary=summary['baseline'],historical_amounts=[4,7],
              source_data=str(source/'fresh_pairs.tsv'),source_results=str(source/'results'/'summary.json'),
              source_prompt=str(behavior_zip)+':run_behavior.py',tokenizer_verified=tok is not None,
              protocol='Unrestricted greedy from original localized zero-shot prompt ending in colon. No answer space is inserted.')
    (out.parent/'archive_baseline.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(f'{len(rows)} exact archived prompts; encoded={tok is not None}; archived greedy 24/24 EN and BG')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--source',type=Path,default=Path('binding-replication'))
    p.add_argument('--behavior-zip',type=Path,default=Path('behavior-delivery/Duration_Behavior_and_Patching.zip'))
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('inputs.json'))
    a=p.parse_args()
    run(a.source,a.behavior_zip,a.assets,a.out)
