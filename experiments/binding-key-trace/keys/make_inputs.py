"""Position-matched assignment swaps in synthetic English and Bulgarian prompts."""
import argparse,json,re
from pathlib import Path
from tokenizers import Tokenizer

EN = [
'The chart lists {a} for {x} days and {b} for {y} days.',
'At follow-up, {a} was recorded for {x} days. {b} was recorded for {y} days.',
'The two courses were {a} for {x} days and {b} for {y} days.',
'History: {a} for {x} days, then {b} for {y} days.',
'Two courses are recorded, {a} for {x} days and {b} for {y} days.',
'The patient reports taking {a} for {x} days and taking {b} for {y} days.',
'Treatment history shows {a} for {x} days. A separate course lists {b} for {y} days.',
'Prior medication records: {a} for {x} days; {b} for {y} days.',
]
BG = [
'В картона са записани {a} за {x} дни и {b} за {y} дни.',
'На контролния преглед е записан {a} за {x} дни. Записан е и {b} за {y} дни.',
'Двата курса са {a} за {x} дни и {b} за {y} дни.',
'Анамнеза: {a} за {x} дни, след това {b} за {y} дни.',
'Описани са два курса, {a} за {x} дни и {b} за {y} дни.',
'Пациентът съобщава прием на {a} за {x} дни и прием на {b} за {y} дни.',
'В анамнезата е описан {a} за {x} дни. В отделен курс е записан {b} за {y} дни.',
'Предишен прием: {a} за {x} дни; {b} за {y} дни.',
]
PROMPT={
'en':('Task: Report only how long the specified medicine was taken in the note. Answer with a number and time unit. If that medicine has no recorded duration, write NONE. Ignore how long symptoms lasted.\n\nNote: ',
      '\nMedicine: ','\nDuration: '),
'bg':('Задача: От извлечението посочи само продължителността на приема на посоченото лекарство. Отговори с число и мерна единица. Ако няма данни за приема му, напиши NONE. Не използвай продължителността на симптомите.\n\nИзвлечение: ',
      '\nЛекарство: ','\nПродължителност: '),
}


def make(cfg,tok):
    out=[]
    for lang,temps,drug in [('en',EN,['aspirin','metformin']),('bg',BG,['аспирин','метформин'])]:
        intro,label,tail=PROMPT[lang]
        for ti,template in enumerate(temps):
            for di,(x,y) in enumerate(((4,7),(7,4))):
                for di_order,names in enumerate((drug,drug[::-1])):
                    note=template.format(a=names[0],b=names[1],x=x,y=y)
                    spans=[(len(intro)+note.index(d),len(intro)+note.index(d)+len(d)) for d in names]
                    digs=[(len(intro)+note.index(str(d)),len(intro)+note.index(str(d))+1) for d in (x,y)]
                    units=[(b+1,b+1+len('days' if lang=='en' else 'дни')) for _,b in digs]
                    for qi,query in enumerate(drug):
                        full=intro+note+label+query+tail
                        enc=tok.encode(full,add_special_tokens=False)
                        ids=[cfg['bos_token_id'],*enc.ids]
                        def indices(s):
                            a,b=s
                            return [j+1 for j,(u,v) in enumerate(enc.offsets) if max(u,a)<min(v,b)]
                        keys=[indices(s) for s in digs]
                        assert all(len(s)==1 for s in keys)
                        keys=[k[0] for k in keys]
                        assert [tok.decode([ids[k]]) for k in keys]==[str(x),str(y)]
                        src=[indices(s) for s in spans]
                        unit=[indices(s) for s in units]
                        assert all(src[j][-1] < keys[j] < unit[j][0] for j in (0,1))
                        assert tok.id_to_token(ids[-1])=='▁'
                        note_id=f'{lang}-{ti}-{di}-{di_order}'
                        peer_note=f'{lang}-{ti}-{di}-{1-di_order}'
                        out.append(dict(id=f'{note_id}-{qi}',key_peer=f'{peer_note}-{qi}',note_id=note_id,lang=lang,
                                        template=ti,drug=query,query=qi,target_slot=names.index(query),order=di_order,
                                        digit_order=di,amounts=[x,y],key_positions=keys,digit_ids=[ids[k] for k in keys],
                                        source_token_positions=src,unit_positions=[u[0] for u in unit],ids=ids,text=full))
    index={r['id']:r for r in out}
    for r in out:
        p=index[r['key_peer']]
        assert r['drug']==p['drug'] and r['target_slot']!=p['target_slot']
        assert r['key_positions']==p['key_positions'] and r['source_token_positions']==p['source_token_positions']
        assert len(r['ids'])==len(p['ids'])
        diff=[i for i,(u,v) in enumerate(zip(r['ids'],p['ids'])) if u!=v]
        assert set(diff)==set(sum(r['source_token_positions'],[])),(r['id'],diff,r['source_token_positions'])
        q=index[r['id'][:-1]+str(1-r['query'])]
        assert len(r['ids'])==len(q['ids']) and q['note_id']==r['note_id']
        assert set(i for i,(u,v) in enumerate(zip(r['ids'],q['ids'])) if u!=v).isdisjoint(set(range(r['unit_positions'][-1]+1)))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    cfg=json.loads((a.assets/'config.json').read_text())
    tok=Tokenizer.from_file(str(a.assets/'tokenizer.json'))
    rows=make(cfg,tok)
    a.output.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
    print(len(rows),'aligned prompts')
