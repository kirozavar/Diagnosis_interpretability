"""Generate and validate the 2 languages × 4 conditions × 32 notes × 2 queries."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tokenizers import Tokenizer
from frames import FRAMES

PROMPT={
'en':('Task: Report only how long the specified medicine was taken in the note. Answer with a number and time unit. If that medicine has no recorded duration, write NONE. Ignore how long symptoms lasted.\n\nNote: ',
      '\nMedicine: ','\nDuration: '),
'bg':('Задача: От извлечението посочи само продължителността на приема на посоченото лекарство. Отговори с число и мерна единица. Ако няма данни за приема му, напиши NONE. Не използвай продължителността на симптомите.\n\nИзвлечение: ',
      '\nЛекарство: ','\nПродължителност: '),
}
DRUG={'en':('aspirin','metformin'),'bg':('аспирин','метформин')}
UNIT={'en':'days','bg':'дни'}
UNQUERIED={'en':'heparin','bg':'хепарин'}
GEOMETRY={'A':[0],'C':[0,1],'P':[1,0],'Q':[1,0,2]}

def build(cfg,tok):
    rows=[]
    for lang in ('en','bg'):
        intro,label,tail=PROMPT[lang]
        drug=DRUG[lang]
        for condition,frames in FRAMES[lang].items():
            assert len(frames)==8
            for ti,frame in enumerate(frames):
                assert all(frame.count('{'+k+'}')==1 for k in ('a','b','c','x','y'))
                for digit_order,amounts in enumerate(((4,7),(7,4))):
                    for order,names in enumerate((drug,drug[::-1])):
                        allnames=(*names,UNQUERIED[lang])
                        note=frame.format(a=names[0],b=names[1],c=allnames[2],x=amounts[0],y=amounts[1])
                        def span(s):
                            start=note.index(s)
                            assert note.count(s)==1,(lang,condition,ti,s)
                            return (start,start+len(s))
                        mentions=[span(n) for n in allnames]
                        digit_spans=[span(str(v)) for v in amounts]
                        unit_spans=[(j+1,j+1+len(UNIT[lang])) for i,j in digit_spans]
                        assert all(note[a:b]==UNIT[lang] for a,b in unit_spans)
                        note_id=f'{lang}-{condition}-{ti}-{digit_order}-{order}'
                        peer_note=f'{lang}-{condition}-{ti}-{digit_order}-{1-order}'
                        for qi,query in enumerate(drug):
                            full=intro+note+label+query+tail
                            enc=tok.encode(full,add_special_tokens=False)
                            ids=[cfg['bos_token_id'],*enc.ids]
                            def indices(s,shift=len(intro)):
                                a,b=s
                                return [j+1 for j,(u,v) in enumerate(enc.offsets) if max(u,a+shift)<min(v,b+shift)]
                            keys=[indices(s) for s in digit_spans]
                            assert all(len(s)==1 for s in keys)
                            keys=[k[0] for k in keys]
                            assert keys==sorted(keys) and keys[0]!=keys[1]
                            assert [tok.decode([ids[k]]) for k in keys]==[str(v) for v in amounts]
                            src=[indices(s) for s in mentions]
                            assert len(set(map(len,src)))==1 and all(src),(note,src)
                            unit=[indices(s) for s in unit_spans]
                            assert all(u and min(u)>k for u,k in zip(unit,keys))
                            assert tok.id_to_token(ids[-1])=='▁'
                            query_start=len(intro)+len(note)+len(label)
                            query_positions=indices((query_start,query_start+len(query)),0)
                            assert query_positions and min(query_positions)>max(keys)
                            key_context=[]
                            for slot,key in enumerate(keys):
                                prior=[j for j,s in enumerate(src) if s[-1]<key]
                                near=sorted(prior,key=lambda j:key-src[j][-1])
                                earliest=near[-1] if near else None
                                near_slot=near[0] if near else None
                                rival_slot=1-slot
                                key_context.append(dict(slot=slot,owner_drug=names[slot],rival_drug=names[rival_slot],
                                    owner_precedes=(slot in prior),rival_precedes=(rival_slot in prior),prior_slots=prior,
                                    nearest_preceding_slot=near_slot,
                                    nearest_preceding_drug=allnames[near_slot] if near_slot is not None else None,
                                    first_preceding_slot=earliest,
                                    first_preceding_drug=allnames[earliest] if earliest is not None else None,
                                    unqueried_precedes=(2 in prior),
                                    nearest_preceding_distance=key-src[near_slot][-1] if near_slot is not None else None,
                                    owner_distance=key-src[slot][-1] if slot in prior else None,
                                    rival_distance=key-src[rival_slot][-1] if rival_slot in prior else None,
                                    unqueried_distance=key-src[2][-1] if 2 in prior else None))
                            focal=key_context[0]
                            expected=GEOMETRY[condition]
                            observed=sorted(focal['prior_slots'],key=lambda j:src[j][0])
                            assert observed==expected,(lang,condition,note,observed)
                            assert focal['first_preceding_slot']==expected[0] and focal['nearest_preceding_slot']==expected[-1]
                            assert key_context[1]['owner_precedes']
                            rows.append(dict(id=f'{note_id}-{qi}',key_peer=f'{peer_note}-{qi}',note_id=note_id,lang=lang,
                                condition=condition,template=ti,drug=query,query=qi,target_slot=names.index(query),order=order,
                                digit_order=digit_order,amounts=list(amounts),key_positions=keys,digit_ids=[ids[k] for k in keys],
                                source_token_positions=src,unit_positions=[u[0] for u in unit],query_positions=query_positions,
                                mentions=[dict(drug=d,positions=s,char_span_in_note=list(ch),owner_slot=j if j<2 else None) for j,(d,s,ch) in enumerate(zip(allnames,src,mentions))],
                                key_context=key_context,answer_position=len(ids)-1,ids=ids,note=note,text=full))
    index={r['id']:r for r in rows}
    notes={}
    assert len(index)==512==len(rows)
    for r in rows:
        i=r['id']; p=index[r['key_peer']]
        assert p['key_peer']==i and r['drug']==p['drug'] and r['query']==p['query'] and r['target_slot']!=p['target_slot']
        for k in ('key_positions','digit_ids','query_positions','unit_positions','source_token_positions','answer_position','lang','condition','template','digit_order','amounts'):
            assert r[k]==p[k],(i,k,r[k],p[k])
        assert len(r['ids'])==len(p['ids'])
        assert r['mentions'][2]==p['mentions'][2],(i,r['mentions'][2],p['mentions'][2])
        diff={j for j,(a,b) in enumerate(zip(r['ids'],p['ids'])) if a!=b}
        assert diff==set(sum(r['source_token_positions'][:2],[])),(i,diff,r['source_token_positions'])
        q=index[f"{r['note_id']}-{1-r['query']}"]
        assert q['note']==r['note'] and q['target_slot']!=r['target_slot'] and len(q['ids'])==len(r['ids'])
        other_diff={j for j,(a,b) in enumerate(zip(r['ids'],q['ids'])) if a!=b}
        assert other_diff==set(r['query_positions'])==set(q['query_positions']),(i,other_diff,r['query_positions'])
        if r['note_id'] in notes:
            assert r['note']==notes[r['note_id']]['note']
        else:
            notes[r['note_id']]=r
    assert len(notes)==256 and len({r['note'] for r in notes.values()})==256
    assert set(Counter((r['lang'],r['condition'],r['template']) for r in rows).values())=={8}
    assert set(Counter((r['lang'],r['condition'],r['target_slot']) for r in rows).values())=={32}
    return rows, list(notes.values())

def audit(rows,notes):
    out=[]
    for lang in ('en','bg'):
        for c in 'ACPQ':
            rr=[r for r in notes if r['lang']==lang and r['condition']==c]
            kc=[r['key_context'][0] for r in rr]
            valid=[x['owner_distance'] for x in kc if x['owner_distance'] is not None]
            rival=[x['rival_distance'] for x in kc if x['rival_distance'] is not None]
            out.append(dict(lang=lang,condition=c,notes=len(rr),prompts=2*len(rr),
                distinct_frames=sorted({r['template'] for r in rr}),
                focal_owner_precedes=sum(x['owner_precedes'] for x in kc),
                focal_rival_precedes=sum(x['rival_precedes'] for x in kc),
                focal_nearest_owner=sum(x['nearest_preceding_slot']==0 for x in kc),
                focal_nearest_rival=sum(x['nearest_preceding_slot']==1 for x in kc),
                focal_nearest_unqueried=sum(x['nearest_preceding_slot']==2 for x in kc),
                focal_first_owner=sum(x['first_preceding_slot']==0 for x in kc),
                focal_first_queried_rival=sum(x['first_preceding_slot']==1 for x in kc),
                focal_unqueried_precedes=sum(x['unqueried_precedes'] for x in kc),
                mention_token_lengths=sorted({len(m['positions']) for r in rr for m in r['mentions']}),
                input_token_range=[min(len(r['ids']) for r in rr),max(len(r['ids']) for r in rr)],
                focal_owner_distance=[min(valid),max(valid)] if valid else None,
                focal_rival_distance=[min(rival),max(rival)] if rival else None,
                second_owner_precedes=sum(r['key_context'][1]['owner_precedes'] for r in rr),
                median_focal_owner_tokens=sorted(valid)[len(valid)//2] if valid else None))
    return dict(n_prompts=len(rows),n_notes=len(notes),paired_name_swaps_verified=True,
                both_same_note_query_swaps_verified=True,transcription='Synthetic English and Bulgarian clinical-text templates; not native-vetted.',groups=out)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path(__file__).parent)
    a=p.parse_args()
    cfg=json.loads((a.assets/'config.json').read_text())
    tok=Tokenizer.from_file(str(a.assets/'tokenizer.json'))
    rows,notes=build(cfg,tok)
    a.out.mkdir(parents=True,exist_ok=True)
    for name,value in [('inputs.json',rows),('audit.json',audit(rows,notes))]:
        f=a.out/(name+'.tmp');f.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        f.replace(a.out/name)
    print(f'{len(rows)} aligned prompts / {len(notes)} unique notes')
    for cell in audit(rows,notes)['groups']: print(cell)

if __name__=='__main__': main()
