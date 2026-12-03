"""Build counterbalanced paired EN/BG prompts with frozen translated suffixes."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tokenizers import Tokenizer
from phrases import PHRASES

SHIFTS={6,13,20}

def append(row, tok, bos, p):
    bare=p is None
    suffix='' if bare else p[row['lang']]
    phrase='bare' if bare else p['id']
    shift=0 if bare else p['shift']
    arm='bare' if bare else phrase
    category='bare' if bare else p['category']
    note=row['note']; pre,tail=row['text'].split(note)
    char_end=len(pre)+len(note)
    old=tok.encode(row['text'],add_special_tokens=False)
    assert [bos,*old.ids]==row['ids']
    pivot=sum(b<=char_end for a,b in old.offsets)
    assert all(a>=char_end for a,b in old.offsets[pivot:]) and all(b<=char_end for a,b in old.offsets[:pivot])
    text=pre+note+suffix+tail
    e=tok.encode(text,add_special_tokens=False)
    assert len(e.ids)-len(old.ids)==shift,(row['id'],phrase,len(e.ids)-len(old.ids),shift)
    assert e.ids[:pivot]==old.ids[:pivot] and e.ids[pivot+shift:]==old.ids[pivot:]
    assert all(char_end<=a<b<=char_end+len(suffix) for a,b in e.offsets[pivot:pivot+shift])
    assert [e.ids[k-1] for k in row['key_positions']]==row['digit_ids']
    assert all(k<=pivot for k in row['key_positions']+row['unit_positions']+sum(row['source_token_positions'][:2],[]))
    ent=row.copy()
    ent.update(note=note+suffix,text=text,ids=[bos,*e.ids],cue_shift=shift,suffix=suffix,phrase_id=phrase,arm=arm,category=category,
               suffix_positions=list(range(pivot+1,pivot+shift+1)),
               query_positions=[k+shift for k in row['query_positions']],answer_position=row['answer_position']+shift)
    for k in ('id','key_peer','note_id'):
        assert ent[k].count(':bare')==1
        ent[k]=ent[k].replace(':bare',':'+arm)
    assert ent['answer_position']==len(ent['ids'])-1 and tok.id_to_token(ent['ids'][-1])=='▁'
    return ent

def write(path,value):
    q=path.with_suffix(path.suffix+'.tmp')
    q.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    q.replace(path)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,required=True)
    parser.add_argument('--primary',type=Path,default=Path('binding-distance/data/inputs.json'))
    parser.add_argument('--out',type=Path,default=Path(__file__).parent)
    parser.add_argument('--include-peer-data',action='store_true',help='write exact historical identity swap donors separately')
    cfg=parser.parse_args()
    tok=Tokenizer.from_file(str(cfg.assets/'tokenizer.json'))
    bos=json.loads((cfg.assets/'config.json').read_text())['bos_token_id']
    bare=[r for r in json.loads(cfg.primary.read_text()) if r['arm']=='bare']
    assert len(bare)==192
    bidx={r['id']:r for r in bare}
    comp=Counter((r['shift'],r['category']) for r in PHRASES)
    assert comp=={(s,c):2 for s in SHIFTS for c in ('neutral','clinical')}
    assert len({r['id'] for r in PHRASES})==len(PHRASES)==12
    checks=[]
    for p in PHRASES:
        info=dict(id=p['id'],cue_shift=p['shift'],category=p['category'])
        for l in ('en','bg'):
            s=p[l]
            assert s.startswith(' ') and s.endswith('.') and not any(ch.isdigit() for ch in s)
            assert not any(n in s.casefold() for n in ('aspirin','metformin','heparin','albumin','аспирин','метформин','хепарин','албумин'))
            e=tok.encode(s,add_special_tokens=False)
            assert len(e.ids)==p['shift'],(p['id'],l,e.tokens)
            info[l]=dict(suffix=s,token_ids=e.ids,tokens=e.tokens)
        checks.append(info)
    # Rotate which diagonal of identity × digit order is retained at each template.
    def frame_index(r):return r['template']+(8 if r['cohort']=='fresh' else 0)
    base=[r for r in bare if r['order']==(r['digit_order']^(frame_index(r)%2))]
    assert len(base)==96
    assert Counter((r['lang'],frame_index(r)) for r in base)=={(l,i):4 for l in ('en','bg') for i in range(12)}
    assert Counter((r['lang'],r['query'],r['order'],r['digit_order']) for r in base)=={(l,q,o,d):6 for l in ('en','bg') for q in (0,1) for o in (0,1) for d in (0,1)}
    rows=[]; peers=[]
    for r in base:
        for ph in [None,*PHRASES]:
            z=append(r,tok,bos,ph)
            dz=append(bidx[r['key_peer']],tok,bos,ph)
            assert z['key_peer']==dz['id'] and dz['key_peer']==z['id']
            assert len(z['ids'])==len(dz['ids'])
            assert [i for i,(a,b) in enumerate(zip(z['ids'],dz['ids'])) if a!=b]==sum(z['source_token_positions'][:2],[])
            assert z['key_positions']==dz['key_positions'] and z['query_positions']==dz['query_positions'] and z['drug']==dz['drug'] and z['target_slot']!=dz['target_slot']
            z['key_peer_in_main']=False
            rows.append(z)
            if cfg.include_peer_data:
                peers.append(dz)
    assert len(rows)==len({r['id'] for r in rows})==1248
    idx={r['id']:r for r in rows}
    assert all(r['key_peer'] not in idx for r in rows)
    for r in rows:
        swap=idx[r['id'].rsplit(':',1)[0]+f":{1-r['query']}"]
        assert swap['note']==r['note'] and len(swap['ids'])==len(r['ids'])
        assert [i for i,(a,b) in enumerate(zip(r['ids'],swap['ids'])) if a!=b]==r['query_positions']
    for info in checks:
        arm=[r for r in rows if r['phrase_id']==info['id']]
        for l in ('en','bg'):
            ii=info[l]['token_ids']
            assert all(ii==[r['ids'][i] for i in r['suffix_positions']] for r in arm if r['lang']==l)
    cells=[]
    for l,a in sorted({(r['lang'],r['arm']) for r in rows}):
        rr=[r for r in rows if (r['lang'],r['arm'])==(l,a)]
        cells.append(dict(lang=l,arm=a,n_prompts=len(rr),n_notes=len({r['base_id'] for r in rr}),cue_shift=rr[0]['cue_shift'],category=rr[0]['category']))
    cfg.out.mkdir(parents=True,exist_ok=True)
    write(cfg.out/'inputs.json',rows)
    if peers:
        assert len(peers)==len({r['id'] for r in peers})==1248
        write(cfg.out/'key_peers.json',peers)
    write(cfg.out/'audit.json',dict(n_prompts=len(rows),n_notes=len({r['note_id'] for r in rows}),n_distinct_bare_notes=len({r['base_id'] for r in rows}),
        selection='Retain order = digit_order XOR parity(global frame index), original frame IDs 0–7 and fresh 8–11.',
        token_insert_and_name_query_peers_verified=True, key_peers_separate=bool(peers), key_peers_in_primary=False,
        semantic_check='Drafted for equivalent propositions across languages; not independently human/native-vetted.',
        phrases=checks,cells=cells))
    print(len(rows),'prompts',len({r['base_id'] for r in rows}),'bare notes',len(peers),'optional peers')
if __name__=='__main__':main()
