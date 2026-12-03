"""Ordered L10H3 / L11H2 tracing and independent greedy extraction on A/B/C/D."""
import argparse,csv,gc,hashlib,json,re
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto as TP,helper as H,numpy_helper as NH
import onnxruntime as ort
from tokenizers import Tokenizer

def instrument(src,dst,cfg):
    m=onnx.load(str(src),load_external_data=False)
    g=m.graph; nodes={x.name:x for x in g.node}
    lm=g.node[-1]; assert lm.name=='/lm_head/MatMul' and lm.op_type=='MatMul'
    original=lm.input[0]; lm.input[0]='chosen_last_hidden'
    g.node.insert(len(g.node)-1,H.make_node('GatherND',[original,'last_indices'],[lm.input[0]]))
    g.input.append(H.make_tensor_value_info('last_indices',TP.INT64,['B',2]))
    del g.output[:]
    def tap(name,sh):
        g.output.append(H.make_tensor_value_info(name,TP.FLOAT,sh))
        return name
    tap('logits',['B',cfg['vocab_size']])
    def find(l,suffix):
        return nodes[f'/model/layers.{l}/self_attn/{suffix}']
    l10=find(10,'Softmax')
    l10i=next(i for i,n in enumerate(g.node) if n.name==l10.name)
    g.initializer.append(NH.from_array(np.array(-np.inf,np.float32),'probe_neg_inf'))
    old=l10.input[0]; l10.input[0]='probe_ordinal_scores'
    g.node.insert(l10i,H.make_node('Where',['l10_block','probe_neg_inf',old],[l10.input[0]]))
    g.input.append(H.make_tensor_value_info('l10_block',TP.BOOL,['B','H','T','T']))
    p10=tap(l10.output[0],['B','H','T','T'])
    p11=tap(find(11,'Softmax').output[0],['B','H','T','T'])
    op=find(11,'MatMul'); assert op.op_type=='MatMul'
    D=cfg['head_dim']
    q=tap(op.input[0],['B','H','T',D]); k=tap(op.input[1],['B','H',D,'T'])
    score=tap(op.output[0],['B','H','T','T'])
    onnx.save(m,str(dst))
    return dict(p10=p10,p11=p11,q=q,k=k,score=score)

def run(sess,cfg,inputs,reads,blocked=None):
    B,T=len(inputs),max(map(len,inputs))
    ii=np.arange(B); ends=np.array([len(x)-1 for x in inputs])
    seq=np.full((B,T),cfg['pad_token_id'],np.int64); mask=np.zeros_like(seq); pos=np.zeros_like(seq)
    for j,x in enumerate(inputs):
        seq[j,:len(x)]=x;mask[j,:len(x)]=1;pos[j,:len(x)]=np.arange(len(x))
    f=dict(input_ids=seq,attention_mask=mask,position_ids=pos,last_indices=np.column_stack([ii,ends]))
    valid={s.name for s in sess.get_inputs()}
    if 'l10_block' in valid:
        f['l10_block']=np.zeros((B,cfg['num_attention_heads'],T,T),bool)
        if blocked:
            for i,(query,keys) in enumerate(blocked):
                assert all(0<=key<query for key in keys)
                f['l10_block'][i,3,query,keys]=True

    for n in valid:
        if n.startswith('past_key_values.'):
            f[n]=np.zeros((B,cfg['num_key_value_heads'],0,cfg['head_dim']),np.float32)
    return dict(zip(reads,sess.run(reads,{k:v for k,v in f.items() if k in valid})))

def validate(records,tok):
    ids={r['id']:r for r in records}
    assert len(records)==len(ids)==512
    assert {r['condition'] for r in records}==set('ABCD')
    for r in records:
        peer=ids[r['key_peer']]
        assert peer['key_peer']==r['id'] and peer['drug']==r['drug'] and peer['target_slot']==1-r['target_slot']
        assert r['key_positions']==peer['key_positions'] and r['digit_ids']==peer['digit_ids']
        assert len(r['ids'])==len(peer['ids'])
        assert tok.id_to_token(r['ids'][-1])=='▁'
        assert [r['ids'][j] for j in r['key_positions']]==r['digit_ids']
        m=r['mentions']; mpeer=peer['mentions']
        assert [z['positions'] for z in m]==[z['positions'] for z in mpeer]
        assert len({len(z['positions']) for z in m})==1
        dif={j for j,(a,b) in enumerate(zip(r['ids'],peer['ids'])) if a!=b}
        assert dif=={j for z in m for j in z['positions']}
        known=sorted({z['drug'] for z in m}); assert len(known)==2 and r['drug'] in known
        assert r['key_positions'][0]<r['key_positions'][1]
        q0=r['key_positions'][0]
        if r['condition']=='B':
            assert q0<min(t for z in m for t in z['positions'])
        if r['condition']=='C':
            vis=[z for z in m if max(z['positions'])<q0]
            assert len({z['drug'] for z in vis})==2
            owner=r['drug'] if r['target_slot']==0 else next(x for x in known if x!=r['drug'])
            assert max(vis,key=lambda z:max(z['positions']))['drug']!=owner
    groups={}
    for r in records: groups.setdefault(r['note_id'],[]).append(r)
    assert len(groups)==256
    for v in groups.values():
        u,w=v
        assert len(v)==2 and {u['target_slot'],w['target_slot']}=={0,1}
        assert u['key_positions']==w['key_positions'] and u['ids'][:u['key_positions'][1]+1]==w['ids'][:w['key_positions'][1]+1]
    for l in ('en','bg'):
        for c in 'ABCD':
            rr=[r for r in records if r['lang']==l and r['condition']==c]
            assert len(rr)==64 and len({r['template'] for r in rr})==8

def audit_attention(r,att):
    known=sorted({z['drug'] for z in r['mentions']})
    a=[]
    for j,k in enumerate(r['key_positions']):
        who=r['drug'] if r['target_slot']==j else next(x for x in known if x!=r['drug'])
        other=next(x for x in known if x!=who)
        m=[dict(drug=z['drug'],start=min(z['positions']),end=max(z['positions']),
                mass=float(att[k,z['positions']].sum()),visible=max(z['positions'])<k) for z in r['mentions']]
        assert all(mn['mass']==0.0 for mn in m if not mn['visible'])
        p=sum(x['mass'] for x in m if x['drug']==who); q=sum(x['mass'] for x in m if x['drug']==other)
        vis=[x for x in m if x['visible']]
        nearest=max(vis,key=lambda x:x['end'])['drug'] if vis else ''
        own=[x for x in vis if x['drug']==who]
        ov=bool(own); rv=any(x['drug']==other for x in vis)
        a.append(dict(note_id=r['note_id'],lang=r['lang'],condition=r['condition'],frame=r['template'],order=r['order'],
                  digit_order=r['digit_order'],slot=j,amount=r['amounts'][j],owner=who,distractor=other,
                  owner_mass=p,distractor_mass=q,owner_visible=ov,distractor_visible=rv,
                  nearest_prior=nearest,owner_gap=min(k-x['end'] for x in own) if own else '',
                  owner_wins=bool(p>q),distractor_wins=bool(q>p),
                  mention_scores_json=json.dumps(m,ensure_ascii=False)))
    return a

def first_pass(sess,cfg,taps,inputs,out,batch):
    collect={}; at={}
    max_decomp=0; max_duplicate_attn=0
    for j in range(0,len(inputs),batch):
        rr=inputs[j:j+batch]
        results=run(sess,cfg,[r['ids'] for r in rr],list(taps.values())+['logits'])
        for i,r in enumerate(rr):
            k1,k2=r['key_positions']; end=len(r['ids'])-1
            q=results[taps['q']][i,2,end,:].copy()
            k=results[taps['k']][i,2,:,:].T[[k1,k2],:].copy()
            p=results[taps['p11']][i,2,end,[k1,k2]]
            ratio=results[taps['score']][i,2,end,[k1,k2]]
            error=float(np.max(np.abs(k@q-ratio)))
            max_decomp=max(max_decomp,error)
            a=audit_attention(r,results[taps['p10']][i,3])
            for ar in a:
                label=(ar['note_id'],ar['slot'])
                if label in at:
                    max_duplicate_attn=max(max_duplicate_attn,abs(at[label]['owner_mass']-ar['owner_mass']),
                                          abs(at[label]['distractor_mass']-ar['distractor_mass']))
                else: at[label]=ar
            logits=results['logits'][i]
            aidx=r['target_slot']; bidx=1-aidx
            t=r['digit_ids'][aidx]; o=r['digit_ids'][bidx]
            collect[r['id']]=dict(q=q,k=k,p=p,score=ratio,greedy_next_digit=int(logits.argmax()),forced_margin=float(logits[t]-logits[o]))
        print('mechanistic capture',j+len(rr),'/',len(inputs),flush=True)
    assert max_decomp<1e-4 and max_duplicate_attn<1e-5,(max_decomp,max_duplicate_attn)
    write_csv(out/'01_name_attention.csv',list(at.values()))
    print('readout 1 complete',flush=True)
    key_rows=[]; l11_rows=[]
    b_first=[]
    for r in inputs:
        u=collect[r['id']]; v=collect[r['key_peer']]
        s=2*r['target_slot']-1
        d=s*np.array([(v['k'][0]-u['k'][0])@u['q'], -(v['k'][1]-u['k'][1])@u['q']])
        if r['condition']=='B':
            e=float(np.max(np.abs(v['k'][0]-u['k'][0])))
            b_first.append(e)
            assert e<=2e-6,e
        row=dict(id=r['id'],note_id=r['note_id'],lang=r['lang'],condition=r['condition'],frame=r['template'],
                 requested_drug=r['drug'],target_slot=r['target_slot'])
        rec=s*float(u['score'][0]-u['score'][1])
        new=rec+float(d.sum())
        key_rows.append(dict(**row,key_swap_first=float(d[0]),key_swap_second=float(d[1]),key_swap_both=float(d.sum()),
                             donor_preferred_before=rec>0,donor_preferred_after=new>0))
        slot=r['target_slot']
        l11_rows.append(dict(**row,target_prob=float(u['p'][slot]),rival_prob=float(u['p'][1-slot]),
                         target_rank_win=bool(u['p'][slot]>u['p'][1-slot]),forced_margin=u['forced_margin'],
                         forced_next_digit_correct=u['greedy_next_digit']==r['digit_ids'][slot],forced_top_id=u['greedy_next_digit']))
    write_csv(out/'02_fixed_query_digit_keys.csv',key_rows)
    print('readout 2 complete',flush=True)
    write_csv(out/'03_digit_attention.csv',l11_rows)
    print('readout 3 complete',flush=True)
    return dict(qk_dot_max_abs_error=max_decomp,two_queries_L10_same_note_attention_max_error=max_duplicate_attn,
                B_first_digit_fixed_key_max_diff=max(b_first))

WORD_NUM={'4':4,'7':7,'four':4,'seven':7,'четири':4,'седем':7}
LINE_IDENT=re.compile(r'^([47]|four|seven|четири|седем)\s+(days|дни)[.!]?$',re.I)
def greedy(sess,cfg,tok,records,out,batch,generation_limit):
    eos=cfg['eos_token_id']; eos=set(eos if isinstance(eos,list) else [eos])
    rows=[]
    for j in range(0,len(records),batch):
        group=records[j:j+batch]; stems=[list(r['ids'][:-1]) for r in group]
        generated=[[] for _ in group]; live=list(range(len(group)))
        for _ in range(generation_limit):
            if not live: break
            z=run(sess,cfg,[stems[i]+generated[i] for i in live],['logits'])['logits'].argmax(axis=-1)
            alive=[]
            for i,t in zip(live,z):
                t=int(t)
                if t in eos: continue
                generated[i].append(t)
                text=tok.decode(generated[i],skip_special_tokens=True)
                if '\n' not in text.lstrip('\n'): alive.append(i)
            live=alive
        for r,gs in zip(group,generated):
            text=tok.decode(gs,skip_special_tokens=True)
            line=text.strip().split('\n',1)[0].strip().casefold()
            m=LINE_IDENT.fullmatch(line)
            expected=int(r['amounts'][r['target_slot']])
            rows.append(dict(id=r['id'],note_id=r['note_id'],condition=r['condition'],lang=r['lang'],frame=r['template'],
                             requested_drug=r['drug'],target_slot=r['target_slot'],expected=expected,
                             generation=text,parsed_amount=WORD_NUM[m.group(1).lower()] if m else '',
                             parsed_unit=m.group(2).lower() if m else '',truncated=(len(gs)==generation_limit and '\n' not in text.strip()),
                             exact_correct=bool(m and WORD_NUM[m.group(1).lower()]==expected)))
        print('greedy extraction',j+len(group),'/',len(records),flush=True)
    write_csv(out/'04_greedy_accuracy.csv',rows)
    return rows

def write_csv(p,rows):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader();w.writerows(rows)

def hash_file(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,required=True);p.add_argument('--records',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--prereg',type=Path,required=True)
    p.add_argument('--threads',type=int,default=5);p.add_argument('--batch',type=int,default=20)
    p.add_argument('--generation-limit',type=int,default=10)
    p.add_argument('--validate-only',action='store_true')
    a=p.parse_args()
    records=json.loads(a.records.read_text()); cfg=json.loads((a.assets/'config.json').read_text())
    tok=Tokenizer.from_file(str(a.assets/'tokenizer.json')); validate(records,tok)
    if a.validate_only:
        print('Validated 256 notes / 512 query prompts'); return
    pre={'prereg_sha256':hash_file(a.prereg),'data_sha256':hash_file(a.records),'analysis_sha256':hash_file(Path(__file__)),
         'summary_sha256':hash_file(Path(__file__).with_name('summarize.py')),
         'generation_limit':a.generation_limit,'timestamp_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'frozen_inputs.json').write_text(json.dumps(pre,indent=2))
    print('Preregistration, data and analysis digests frozen',flush=True)
    graph=a.out/'probe_augmented.onnx'
    opts=ort.SessionOptions();opts.intra_op_num_threads=a.threads;opts.enable_cpu_mem_arena=False;opts.enable_mem_pattern=False
    try:
        taps=instrument(a.assets/'model.onnx',graph,cfg);gc.collect()
        s=ort.InferenceSession(str(graph),sess_options=opts,providers=['CPUExecutionProvider']);graph.unlink()
        checks=first_pass(s,cfg,taps,records,a.out,a.batch)
        (a.out/'audit_checks.json').write_text(json.dumps(checks,indent=2))
        greedy(s,cfg,tok,records,a.out,a.batch,a.generation_limit)
        print('readout 4 complete',flush=True)
    finally:
        graph.unlink(missing_ok=True)

if __name__=='__main__': main()
