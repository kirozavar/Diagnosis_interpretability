"""L10H3 mass, fixed-Q drug swap, L11H2 ranks, and free extraction; old C edge probes."""
import argparse,csv,gc,json,re,datetime
from pathlib import Path
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from probe_base import instrument,run,greedy,write_csv,hash_file

def qmass(r,z):
    focal=r['key_positions'][0]
    m=sorted(r['mentions'],key=lambda x:x['positions'][0])
    vis=[x for x in m if max(x['positions'])<focal]
    scores={x['drug']:float(z[x['positions']].sum()) for x in m}
    assert all(scores[x['drug']]==0 for x in m if x not in vis)
    who=r['drug'] if r['target_slot']==0 else next(x['drug'] for x in m if x['owner_slot']==0)
    other=next(x['drug'] for x in m if x['owner_slot']==1)
    first,nearest=m[0]['drug'],vis[-1]['drug']
    winner=max(scores,key=scores.get)
    assert sum(v==scores[winner] for v in scores.values())==1 or scores[winner]==0
    return dict(owner=who,first=first,nearest=nearest,visible=len(vis),owner_mass=scores[who],rival_mass=scores[other],
                third_mass=sum(v for d,v in scores.items() if d not in (who,other)),first_mass=scores[first],nearest_mass=scores[nearest],
                winner=winner if scores[winner]>0 else '',owner_wins=scores[who]>max(v for d,v in scores.items() if d!=who),
                name_scores=json.dumps(scores,ensure_ascii=False))

def grab(sess,cfg,taps,rows,batch,mode=None):
    out={}
    for start in range(0,len(rows),batch):
        rs=rows[start:start+batch]
        blocks=None if mode is None else [(r['key_positions'][0],r[mode]) for r in rs]
        ans=run(sess,cfg,[r['ids'] for r in rs],list(taps.values())+['logits'],blocked=blocks)
        for i,r in enumerate(rs):
            k1,k2=r['key_positions'];e=len(r['ids'])-1
            q=ans[taps['q']][i,2,e].copy();k=ans[taps['k']][i,2].T[[k1,k2]].copy()
            probs=ans[taps['p11']][i,2,e,[k1,k2]].copy()
            z=ans[taps['p10']][i,3,k1].copy()
            assert np.max(np.abs(k@q-ans[taps['score']][i,2,e,[k1,k2]]))<1e-4
            if mode is not None: assert np.all(z[r[mode]]==0) and abs(float(z.sum())-1)<5e-6
            out[r['id']]=(q,k,probs,z,int(ans['logits'][i].argmax()))
        print('capture',mode or 'clean',start+len(rs),'/',len(rows),flush=True)
    return out

def keydelta(r,c,qp):
    u,v=c[r['id']][1],c[r['key_peer']][1]
    d=(v-u)@qp[r['id']][0]
    s=2*r['target_slot']-1
    return s*float(d[0]),-s*float(d[1])

def mark_old(records,tok):
    lex=re.compile(r'\b(?:първ|втор|началн|следващ)\w*\b',re.I)
    nouns=re.compile(r'^\s+(?:курс\w*|ред\w*)\b',re.I)
    for r in records:
        note=r['note']; start=r['text'].index(note); focal=r['key_positions'][0]
        enc=tok.encode(r['text'],add_special_tokens=False)
        assert r['ids'][1:]==enc.ids
        def tokens(a,b):
            return {i+1 for i,(l,h) in enumerate(enc.offsets) if max(l,start+a)<min(h,start+b) and i+1<focal}
        ords=set(); expanded=set(); ls=[]
        if r['lang']=='bg':
            for m in lex.finditer(note):
                vis=tokens(m.start(),m.end())
                if not vis:continue
                ls.append(m.group())
                ords|=vis
                noun=nouns.match(note[m.end():])
                expanded|=tokens(m.start(),m.end()+(noun.end() if noun else 0))
        drug={j for m in r['mentions'] for j in m['positions']}
        rival=[m for m in r['mentions'] if m.get('owner_slot')==1]
        if not rival:
            words={m['drug'] for m in r['mentions'] if max(m['positions'])<focal}
            owner=r['drug'] if r['target_slot']==0 else next(w for w in words if w!=r['drug'])
            rival=[m for m in r['mentions'] if m['drug']!=owner]
        assert len(rival)==1
        near=sorted((j for j in range(max(1,min(ords,default=focal)-5),focal) if j not in ords|expanded|drug),
                    key=lambda j:min(abs(j-o) for o in ords) if ords else 0)
        assert len(near)>=len(ords)
        r.update(ordinal_core=sorted(ords),ordinal_phrase=sorted(expanded),ordinal_words=ls,
                 block_ordinal=sorted(ords),block_control=near[:len(ords)],
                 block_rival=rival[0]['positions'])
    return records

def old_analysis(sess,cfg,taps,old,tok,out,batch):
    R=mark_old([r for r in old if r['condition']=='C'],tok)
    clean=grab(sess,cfg,taps,R,batch)
    rival=grab(sess,cfg,taps,R,batch,'block_rival')
    O=[r for r in R if r['lang']=='bg' and r['template']>=4];assert len(O)==32 and all(r['ordinal_core'] for r in O)
    ordblock=grab(sess,cfg,taps,O,batch,'block_ordinal')
    control=grab(sess,cfg,taps,O,batch,'block_control')
    allout=[]
    for r in R:
        a=clean[r['id']][3];f=r['key_positions'][0]
        drug=qmass(r,a)
        top=sorted(range(f),key=lambda j:-a[j])[:5]
        row=dict(lang=r['lang'],frame=r['template'],note_id=r['note_id'],id=r['id'],target_slot=r['target_slot'],
            **drug,ordinal_tokens=len(r['ordinal_core']),ordinal_phrase_tokens=len(r['ordinal_phrase']),
            ordinal_mass=float(a[r['ordinal_core']].sum()),ordinal_phrase_mass=float(a[r['ordinal_phrase']].sum()),
            nearest_control_mass=float(a[r['block_control']].sum()),ordinal_words=';'.join(r['ordinal_words']),
            top_five=json.dumps([{'token':tok.id_to_token(r['ids'][j]),'mass':float(a[j]),'role':'ordinal core' if j in r['ordinal_core'] else
                                 'name' if any(j in m['positions'] for m in r['mentions']) else 'other','index':j} for j in top],ensure_ascii=False))
        for mode,cs in [('clean',clean),('block_rival',rival),('block_ordinal',ordblock),('block_control',control)]:
            if r['id'] in cs:
                u,v=keydelta(r,cs,clean)
                row[mode+'_first_key']=u;row[mode+'_both_keys']=u+v
            else:
                row[mode+'_first_key']='';row[mode+'_both_keys']=''
        allout.append(row)
    write_csv(out/'previous_C_ordinal_and_edges.csv',allout)

def validate(R,tok):
    d={r['id']:r for r in R}; assert len(d)==len(R)==512
    for r in R:
        m=r['mentions']; own=next(x for x in m if x['owner_slot']==0); rv=next(x for x in m if x['owner_slot']==1)
        third=next(x for x in m if x not in (own,rv))
        assert len(m)==3 and len({x['drug'] for x in m})==3 and len({len(x['positions']) for x in m})==1
        f=r['key_positions'][0]; order=sorted(m,key=lambda x:min(x['positions'])); seen=[x for x in order if max(x['positions'])<f]
        assert len(seen)==dict(A=1,C=2,P=2,Q=3)[r['condition']]
        first,nearest=order[0],seen[-1]
        assert (first,nearest)=={'A':(own,own),'C':(own,rv),'P':(rv,own),'Q':(rv,third)}[r['condition']]
        mate=d[r['key_peer']]
        assert mate['key_peer']==r['id'] and mate['drug']==r['drug'] and mate['target_slot']!=r['target_slot']
        assert mate['key_positions']==r['key_positions'] and mate['digit_ids']==r['digit_ids']
        assert len(mate['ids'])==len(r['ids']) and tok.id_to_token(r['ids'][-1])=='▁'
        assert r['drug']!=third['drug'] and {j for j,(a,b) in enumerate(zip(r['ids'],mate['ids'])) if a!=b}==set(own['positions']+rv['positions'])
    for l in ['en','bg']:
        for c in 'ACPQ':
            z=[r for r in R if r['condition']==c and r['lang']==l]
            assert len(z)==64 and len({x['note_id'] for x in z})==32 and len({x['template'] for x in z})==8

def summarize(R,x,behavior,out):
    shortlist=[]
    for r in R:
        q,k,p,z,top=x[r['id']]; slot=r['target_slot']; a,b=keydelta(r,x,x)
        shortlist.append(dict(id=r['id'],note_id=r['note_id'],condition=r['condition'],lang=r['lang'],frame=r['template'],slot=slot,
            **qmass(r,z),key_swap_first=a,key_swap_second=b,key_swap_both=a+b,answer_digit_rank=bool(p[slot]>p[1-slot]),
            answer_greedy_next_digit=top==r['digit_ids'][slot],answer_digit_p=float(p[slot]),answer_rival_digit_p=float(p[1-slot])))
    write_csv(out/'factorial_per_prompt.csv',shortlist)
    d={}
    for l in ['en','bg']:
        d[l]={}
        for c in 'ACPQ':
            rs=[r for r in shortlist if r['lang']==l and r['condition']==c]
            bs=[r for r in behavior if r['lang']==l and r['condition']==c]
            ns=[r for r in rs if r['slot']==0]; assert len(ns)==32
            assert all(ns[i]['name_scores']==next(r['name_scores'] for r in rs if r['note_id']==ns[i]['note_id'] and r['slot']==1) for i in range(len(ns)))
            both=lambda rows,field:sum(all(r[field] for r in rows if r['note_id']==k['note_id']) for k in ns)
            d[l][c]={'notes':32,'owner_wins':sum(r['owner_wins'] for r in ns),
                     'first_wins':sum(r['winner']==r['first'] for r in ns),'nearest_wins':sum(r['winner']==r['nearest'] for r in ns),
                     'mean_owner_mass':float(np.mean([r['owner_mass'] for r in ns])),
                     'mean_rival_mass':float(np.mean([r['rival_mass'] for r in ns])),
                     'mean_third_mass':float(np.mean([r['third_mass'] for r in ns])),
                     **{q:float(np.mean([r[q] for r in rs])) for q in ['key_swap_first','key_swap_second','key_swap_both']},
                    'answers_head_both':both(rs,'answer_digit_rank'),'greedy_both':both(bs,'exact_correct'),
                    'greedy_queries':sum(r['exact_correct'] for r in bs)}
    (out/'summary.json').write_text(json.dumps(d,indent=2))
    print(json.dumps(d),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ['assets','inputs','previous','prereg','out']:p.add_argument('--'+x,type=Path,required=True)
    p.add_argument('--retrospective-ready',type=Path);p.add_argument('--batch',type=int,default=24)
    p.add_argument('--threads',type=int,default=5)
    a=p.parse_args()
    if a.retrospective_ready and not a.retrospective_ready.is_file():p.error('Finish retrospective first')
    cfg=json.loads((a.assets/'config.json').read_text())
    tok=Tokenizer.from_file(str(a.assets/'tokenizer.json'))
    R=json.loads(a.inputs.read_text());validate(R,tok);a.out.mkdir(parents=True,exist_ok=True)
    f={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
       **{k:hash_file(v) for k,v in [('prereg',a.prereg),('inputs',a.inputs),('previous',a.previous),('code',Path(__file__)),
                                 ('probe_base',Path(__file__).with_name('probe_base.py'))]}}
    (a.out/'frozen_inputs.json').write_text(json.dumps(f,indent=2))
    path=a.out/'temporary.onnx'
    opts=ort.SessionOptions();opts.intra_op_num_threads=a.threads;opts.enable_cpu_mem_arena=False;opts.enable_mem_pattern=False
    try:
        taps=instrument(a.assets/'model.onnx',path,cfg);gc.collect()
        s=ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider']);path.unlink()
        old_analysis(s,cfg,taps,json.loads(a.previous.read_text()),tok,a.out,a.batch)
        x=grab(s,cfg,taps,R,a.batch)
        behavior=greedy(s,cfg,tok,R,a.out,a.batch,10)
        summarize(R,x,behavior,a.out)
    finally:path.unlink(missing_ok=True)
if __name__=='__main__':main()
