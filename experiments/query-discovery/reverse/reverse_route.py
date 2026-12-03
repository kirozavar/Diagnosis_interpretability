"""Counterfactual reverse-route screen and shortlisted Gemma attention edge tests."""
import argparse
import csv
import gc
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import TensorProto as T, helper as H,numpy_helper as NH
import onnxruntime as ort
from tokenizers import Tokenizer

ROLES=('name0','name1','unit0','unit1')


def build(src,dst,cfg):
    m=onnx.load(str(src),load_external_data=False)
    g=m.graph; nn=g.node
    nh=cfg['num_attention_heads'];dh=cfg['head_dim'];L=cfg['num_hidden_layers'];D=nh*dh
    caps=[]
    def info(n,t,sh):return H.make_tensor_value_info(n,t,sh)
    g.initializer.append(NH.from_array(np.array(-np.inf,np.float32),'reverse_neg_inf'))
    for l in range(L):
        p=f'/model/layers.{l}/self_attn/'
        i,sm=next((i,n) for i,n in enumerate(nn) if n.name.startswith(p) and n.op_type=='Softmax')
        axis=next(a.i for a in sm.attribute if a.name=='axis')
        assert axis in (-1,3)
        score=sm.input[0]; sm.input[0]=f'reverse_blocked_scores_{l}'
        g.initializer.append(NH.from_array(np.array(l,np.int64),f'reverse_l_{l}'))
        nn.insert(i,H.make_node('Gather',['reverse_masks',f'reverse_l_{l}'],[f'reverse_mask_{l}'],axis=0))
        nn.insert(i+1,H.make_node('Where',[f'reverse_mask_{l}','reverse_neg_inf',score],[sm.input[0]]))
        o=next(n for n in nn if n.name==p+'o_proj/MatMul')
        source=o.input[0]
        parents={a:n for n in nn for a in n.output}
        r=parents[source]
        tr=parents[r.input[0]]
        assert r.op_type=='Reshape' and tr.op_type=='Transpose'
        assert list(next(a.ints for a in tr.attribute if a.name=='perm'))==[0,2,1,3]
        assert list(next(a.dims for a in g.initializer if a.name==o.input[1]))==[D,cfg['hidden_size']]
        caps.append((source,sm.output[0]))
    head=nn[-1]
    assert head.name=='/lm_head/MatMul' and head.output[0]=='logits'
    src0=head.input[0]
    head.input[0]='reverse_final_resid'
    nn.insert(len(nn)-1,H.make_node("GatherND",[src0,'last_indices'],[head.input[0]]))
    del g.output[:]
    g.output.append(info('logits',T.FLOAT,['B',cfg['vocab_size']]))
    for n,t,sh in [('last_indices',T.INT64,['B',2]),('spots',T.INT64,['B','R',2]),
                   ('answer_edges',T.INT64,['B',nh,'R',4]),
                   ('audit_edges',T.INT64,['B',nh,'R','K',4]),('reverse_masks',T.BOOL,[L,'B',nh,'S','S'])]:
        g.input.append(info(n,t,sh))
    for l,(act,pr) in enumerate(caps):
        nn.append(H.make_node('GatherND',[act,'spots'],[f'w{l}']))
        nn.append(H.make_node('GatherND',[pr,'answer_edges'],[f'a{l}']))
        nn.append(H.make_node('GatherND',[pr,'audit_edges'],[f'p{l}']))
        g.output.append(info(f'w{l}',T.FLOAT,['B','R',D]))
        g.output.append(info(f'a{l}',T.FLOAT,['B',nh,'R']))
        g.output.append(info(f'p{l}',T.FLOAT,['B',nh,'R','K']))
    onnx.save(m,str(dst))


def setup(sess,cfg,examples):
    lens=np.asarray([len(r['ids']) for r in examples],np.int64)
    B=len(lens); t=int(max(lens)); heads=cfg['num_attention_heads']; L=cfg['num_hidden_layers']
    ids=np.full((B,t),cfg['pad_token_id'],np.int64)
    pos=np.zeros_like(ids); mask=np.zeros_like(ids)
    for i,r in enumerate(examples):
        ids[i,:lens[i]]=r['ids'];pos[i,:lens[i]]=np.arange(lens[i]);mask[i,:lens[i]]=1
    roles=np.asarray([r['positions'] for r in examples],np.int64); n=roles.shape[1]
    digs=np.asarray([r['key_positions'] for r in examples],np.int64)
    b=np.arange(B); h=np.arange(heads)
    b_sp=np.broadcast_to(b[:,None],roles.shape)
    shape=(B,heads,n)
    answer=np.stack([np.broadcast_to(z,shape) for z in (b[:,None,None],h[None,:,None],(lens-1)[:,None,None],roles[:,None,:])],axis=-1)
    shape=(B,heads,n,2)
    audit=np.stack([np.broadcast_to(z,shape) for z in (b[:,None,None,None],h[None,:,None,None],roles[:,None,:,None],digs[:,None,None,:])],axis=-1)
    base=dict(input_ids=ids,position_ids=pos,attention_mask=mask,last_indices=np.column_stack([b,lens-1]),
              spots=np.stack([b_sp,roles],axis=-1),answer_edges=answer,audit_edges=audit,reverse_masks=np.zeros((L,B,heads,t,t),bool))
    for it in sess.get_inputs():
        if it.name.startswith('past_key_values.'):
            base[it.name]=np.zeros((B,cfg['num_key_value_heads'],0,cfg['head_dim']),np.float32)
    return {i.name:base[i.name] for i in sess.get_inputs()}


def load_inputs(path,tok):
    orig=[r for r in json.loads(path.read_text()) if r['condition'] in ('A','C')]
    assert len(orig)==256
    digit_ids=[tok.token_to_id(str(d)) for d in (3,4,7)]
    assert [tok.decode([x]) for x in digit_ids]==['3','4','7']
    for r in orig:
        meds=r['source_token_positions'][:2]
        n=len(meds[0]); assert len(meds[1])==n==(1 if r['lang']=='en' else 3)
        spans=[list(meds[0]),list(meds[1]),[r['unit_positions'][0]],[r['unit_positions'][1]]]
        r['role_spans']=spans;r['positions']=sum(spans,[])
        r['role_indices']=[list(range(sum(map(len,spans[:i])),sum(map(len,spans[:i+1])))) for i in range(len(spans))]
        assert all(r['key_positions'][i]<r['unit_positions'][i] for i in (0,1))
        assert r['answer_position']==len(r['ids'])-1 and tok.id_to_token(r['ids'][-1])=='▁'
    by_id={r['id']:r for r in orig}
    for r in orig:
        swap=by_id[r['id'].rsplit('-',1)[0]+f"-{1-r['query']}"]
        assert swap['note']==r['note'] and len(swap['ids'])==len(r['ids'])
        assert [i for i,(a,b) in enumerate(zip(r['ids'],swap['ids'])) if a!=b]==r['query_positions']
    # Counterfactual panel uses exact token twins varying one source digit at a time.
    panels=[]
    for r in orig:
        if r['query'] or r['digit_order']:
            continue
        for slot in (0,1):
            ids=r['ids'].copy()
            ids[r['key_positions'][1-slot]]=digit_ids[0]
            for a,x in zip((4,7),digit_ids[1:]):
                z=ids.copy();z[r['key_positions'][slot]]=x
                panels.append({**r,'ids':z,'source_slot':slot,'intervention_digit':a})
    assert len(panels)==256
    for a,z in zip(panels[::2],panels[1::2]):
        assert [i for i,(u,v) in enumerate(zip(a['ids'],z['ids'])) if u!=v]==[a['key_positions'][a['source_slot']]]
    return orig,panels

def roles_mean(x,indices,axis):
    return np.stack([np.take(x,j,axis=axis).mean(axis=axis) for j in indices],axis=axis)

def select_rows(rows,lang):
    return [r for r in rows if r['lang']==lang]

def panels_activation(sess,cfg,panel,batch):
    L=cfg['num_hidden_layers']; Hh=cfg['num_attention_heads']; d=cfg['head_dim']
    fields=[f'w{l}' for l in range(L)]
    out={}
    for lang in ('en','bg'):
        rows=select_rows(panel,lang)
        writer=[]
        for j in range(0,len(rows),batch):
            b=rows[j:j+batch]
            inp=setup(sess,cfg,b)
            e=np.stack(sess.run(fields,inp),axis=1).reshape(len(b),L,len(b[0]['positions']),Hh,d)
            writer.append(roles_mean(e,b[0]['role_indices'],2))  # B,L,R,H,D
        out[lang]=np.concatenate(writer)
        print('digit-counterfactual screening captures',lang,len(rows),flush=True)
    return out

def writer_screen(panel,acts):
    allrows=[]; detail=[]
    for lang,raw in acts.items():
        rows=select_rows(panel,lang)[::2]
        delta=raw[1::2].astype(np.float64)-raw[::2].astype(np.float64)
        frames=np.asarray([r['template'] for r in rows])
        for c in ('A','C'):
            for s in (0,1):
                ix=[i for i,r in enumerate(rows) if (r['condition'],r['source_slot'])==(c,s)]
                for ri,role in enumerate(ROLES):
                    d=delta[ix,:,ri] # n,L,H,d
                    f=frames[ix]
                    source=[r['key_positions'][s] for r in (rows[i] for i in ix)]
                    available=np.array([max(r['role_spans'][ri])>q for q,r in zip(source,(rows[i] for i in ix))])
                    assert np.all(available) or not np.any(available)
                    norm=np.linalg.norm(d,axis=-1)
                    if not np.any(available):
                        assert np.max(norm)==0,(lang,c,s,role,float(np.max(norm)))
                    train=f<6
                    train_mean=d[train].mean(axis=0)
                    tm=np.linalg.norm(train_mean,axis=-1)
                    proj=(d*train_mean).sum(-1)/np.maximum(tm,1e-30)
                    align=proj/np.maximum(norm,1e-30)
                    for l in range(d.shape[1]):
                        for h in range(d.shape[2]):
                            test=~train
                            allrows.append(dict(lang=lang,condition=c,source_slot=s,receiver=role,layer=l,head=h,
                                                causal_receiver=bool(available[0]),n_train=int(train.sum()),n_test=int(test.sum()),
                                                train_norm=float(norm[train,l,h].mean()),train_contrast_axis_norm=float(tm[l,h]),
                                                heldout_mean_norm=float(norm[test,l,h].mean()),heldout_mean_signed_projection=float(proj[test,l,h].mean()),
                                                heldout_mean_cosine=float(align[test,l,h].mean()),
                                                heldout_correct_pair_order=int((proj[test,l,h]>0).sum())))
                    for j,i in enumerate(ix):
                        detail.append(dict(id=rows[i]['id'],lang=lang,condition=c,source_slot=s,receiver=role,
                                           template=int(f[j]),heldout=bool(not train[j]),causal_receiver=bool(available[j]),
                                           l2_by_layer_head=norm[j].tolist(),
                                           fixed_train_direction_projection=proj[j].tolist()))
    return allrows,detail

def archived_attention(sess,cfg,orig,batch):
    L=cfg['num_hidden_layers']; Hh=cfg['num_attention_heads']
    logits={}; attention={}; rows=[]
    for lang in ('en','bg'):
        rr=select_rows(orig,lang)
        for j in range(0,len(rr),batch):
            b=rr[j:j+batch]
            inp=setup(sess,cfg,b)
            outs=sess.run(['logits',*[f'a{l}' for l in range(L)]],inp)
            raw=np.stack(outs[1:],axis=1)  # B,L,H,R
            roles=np.stack([np.take(raw,k,axis=-1).sum(axis=-1) for k in b[0]['role_indices']],axis=-1)
            for i,r in enumerate(b):
                logits[r['id']]=outs[0][i].copy()
                attention[r['id']]=roles[i]
        print('query-swap answer-edge captures',lang,len(rr),flush=True)
    for lang in ('en','bg'):
        for c in ('A','C'):
            unique=[r for r in orig if r['lang']==lang and r['condition']==c and r['query']==0]
            for s in (0,1):
                orient=[]
                for r in unique:
                    twin=r['id'].rsplit('-',1)[0]+'-1'
                    assert twin in attention
                    if r['target_slot']==s:
                        orient.append(np.stack([attention[r['id']],attention[twin]],axis=0))
                    else:
                        orient.append(np.stack([attention[twin],attention[r['id']]],axis=0))
                x=np.stack(orient)
                train=np.array([r['template']<6 for r in unique])
                for l in range(L):
                    for h in range(Hh):
                        for i,role in enumerate(ROLES):
                            a=x[:,0,l,h,i];z=x[:,1,l,h,i]
                            rows.append(dict(lang=lang,condition=c,source_slot=s,receiver=role,layer=l,head=h,n_notes=len(x),
                                             train_target_mass=float(a[train].mean()),train_nontarget_mass=float(z[train].mean()),train_query_delta=float((a-z)[train].mean()),
                                             heldout_target_mass=float(a[~train].mean()),heldout_nontarget_mass=float(z[~train].mean()),
                                             heldout_query_delta=float((a-z)[~train].mean()),heldout_positive_deltas=int(((a-z)[~train]>0).sum())))
    return rows,logits,attention


def choose(writer,reader):
    typed=[]
    for lang in ('en','bg'):
        for c,s,role in [('A',0,'name1'),('A',0,'unit0'),('C',0,'unit0'),('C',1,'unit1')]:
            w=[p for p in writer if (p['lang'],p['condition'],p['source_slot'],p['receiver'])==(lang,c,s,role)]
            # Nominate on training contrast magnitude; heldout never used to choose.
            maximum=max(w,key=lambda p:p['train_contrast_axis_norm'])
            rs=[p for p in reader if (p['lang'],p['condition'],p['source_slot'],p['receiver'])==(lang,c,s,role)
                and p['layer']>maximum['layer']]
            best=max(rs,key=lambda p:p['train_query_delta']) if rs else None
            if best is None:
                # A writer in the last block cannot route forward to another reader.
                ordered=sorted(w,key=lambda p:p['train_contrast_axis_norm'],reverse=True)
                maximum=next(p for p in ordered if p['layer']<17)
                rs=[p for p in reader if (p['lang'],p['condition'],p['source_slot'],p['receiver'])==(lang,c,s,role)
                    and p['layer']>maximum['layer']]
                best=max(rs,key=lambda p:p['train_query_delta'])
            mass=max(rs,key=lambda p:p['train_target_mass'])
            typed.append(dict(writer=maximum,reader=best,reader_by_mass=mass))
    return typed


def verify_edges(result,seen,descriptor):
    for i,h,ri,s in descriptor:
        assert result[i,h,ri,s]==0,(descriptor,result[i,h,ri,s])
        seen.append(0)


def verify_writer_local(sess,cfg,panel,acts,choices):
    output=[]
    L=cfg['num_hidden_layers'];Hh=cfg['num_attention_heads'];d=cfg['head_dim']
    for candidate in choices:
        w=candidate['writer']
        lang=w['lang'];slot=w['source_slot'];role=w['receiver']; l=w['layer'];h=w['head']; ri=ROLES.index(role)
        rows=select_rows(panel,lang)
        clean=acts[lang][:,l,ri,h].astype(np.float64)
        pair=[i for i in range(0,len(rows),2) if (rows[i]['condition'],rows[i]['source_slot'])==(w['condition'],slot)]
        train=[i for i in pair if rows[i]['template']<6]
        test=[i for i in pair if rows[i]['template']>=6]
        axis=np.mean(clean[np.asarray(train)+1]-clean[train],axis=0)
        axis/=np.linalg.norm(axis)
        sel=[u for i in test for u in (i,i+1)]
        b=[rows[i] for i in sel]
        feed=setup(sess,cfg,b)
        e=feed['reverse_masks']
        audit=[]
        for i,r in enumerate(b):
            for k in r['role_indices'][ri]:
                e[l,i,h,r['positions'][k],r['key_positions'][slot]]=True
                audit.append((i,h,k,slot))
        coords,attention=sess.run([f'w{l}',f'p{l}'],feed)
        verify_edges(attention,[],audit)
        x=coords.reshape(len(b),len(b[0]['positions']),Hh,d)
        updated=x[:,b[0]['role_indices'][ri],h].mean(axis=1).astype(np.float64)
        for j,i in enumerate(test):
            old=clean[i+1]-clean[i]
            new=updated[2*j+1]-updated[2*j]
            output.append(dict(lang=lang,condition=w['condition'],source_slot=slot,receiver=role,layer=l,head=h,
                               id=rows[i]['id'],template=rows[i]['template'],
                               clean_norm=float(np.linalg.norm(old)),blocked_norm=float(np.linalg.norm(new)),
                               clean_projection=float(old@axis),blocked_projection=float(new@axis),
                               blocked_attention_probability=0.0))
    return output


def effect(sess,cfg,orig,logits,choices,checkpoint):
    trials=[]
    for selected in choices:
        w=selected['writer'];r=selected['reader']
        l=w['lang']; c=w['condition']; s=w['source_slot'];role=w['receiver']; ri=ROLES.index(role)
        rows=[t for t in orig if (t['lang'],t['condition'])==(l,c) and t['template']>=6]
        # Only the held-out frame pair is used in the causal follow-up.
        for mode in ('writer_edge','reader_edge','both_edges','direct_reference','direct_plus_reverse'):
            for start in range(0,len(rows),16):
                sub=rows[start:start+16]
                feed=setup(sess,cfg,sub); E=feed['reverse_masks']
                wa=mode in ('writer_edge','both_edges','direct_plus_reverse')
                ra=mode in ('reader_edge','both_edges','direct_plus_reverse')
                da=mode in ('direct_reference','direct_plus_reverse')
                descriptor=[]
                for i,x in enumerate(sub):
                    if wa:
                        for index in x['role_indices'][ri]:
                            p=x['positions'][index]; assert x['key_positions'][s]<p
                            E[w['layer'],i,w['head'],p,x['key_positions'][s]]=True
                            descriptor.append((i,w['head'],index,s))
                    if ra:
                        E[r['layer'],i,r['head'],x['answer_position'],x['role_spans'][ri]]=True
                    if da:
                        for dl,dh in [(11,2),(12,1)]:
                            E[dl,i,dh,x['answer_position'],x['key_positions']]=True
                ask=['logits']; adds=[]
                if wa: adds.append(f"p{w['layer']}")
                if ra: adds.append(f"a{r['layer']}")
                val=dict(zip(ask+adds,sess.run(ask+adds,feed)))
                if wa: verify_edges(val[f"p{w['layer']}"],[],descriptor)
                if ra:
                    for i,x in enumerate(sub):
                        assert not np.any(val[f"a{r['layer']}"][i,r['head'],x['role_indices'][ri]])
                for i,x in enumerate(sub):
                    t=x['target_slot']; a,b=x['digit_ids']
                    base=logits[x['id']]
                    post=val['logits'][i]
                    cv=float(base[a]-base[b]);pv=float(post[a]-post[b])
                    direction=1 if t==0 else -1
                    trials.append(dict(lang=l,condition=c,source_slot=s,receiver=role,id=x['id'],note_id=x['note_id'],template=x['template'],
                                       writer_layer=w['layer'],writer_head=w['head'],reader_layer=r['layer'],reader_head=r['head'],
                                       target_slot=t,source_is_target=(t==s),mode=mode,clean_slot0_minus_slot1=cv,post_slot0_minus_slot1=pv,
                                       clean_target_minus_rival=direction*cv,post_target_minus_rival=direction*pv,
                                       source_margin_shift=(pv-cv)*(1 if s==0 else -1),
                                       clean_full_vocab_correct=int(np.argmax(base))==x['digit_ids'][t],
                                       post_full_vocab_correct=int(np.argmax(post))==x['digit_ids'][t]))
        datawrite(checkpoint/'causal_trials.csv',trials)
        datawrite(checkpoint/'causal_summary.csv',summarize(trials))
        print('causal shortlist',l,c,s,role,'writer',w['layer'],w['head'],'reader',r['layer'],r['head'],flush=True)
    return trials

def datawrite(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp')
    if p.suffix=='.csv':
        with tmp.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=x[0]);w.writeheader();w.writerows(x)
    else:
        tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    tmp.replace(p)

def summarize(rows):
    out=[]
    keys=('lang','condition','source_slot','receiver','mode','source_is_target')
    for key in sorted({tuple(r[k] for k in keys) for r in rows}):
        rr=[r for r in rows if tuple(r[k] for k in keys)==key]
        out.append(dict(**dict(zip(keys,key)),n=len(rr),
                        mean_source_margin_shift=float(np.mean([r['source_margin_shift'] for r in rr])),
                        mean_clean_margin=float(np.mean([r['clean_target_minus_rival'] for r in rr])),
                        mean_post_margin=float(np.mean([r['post_target_minus_rival'] for r in rr])),
                        full_vocab_clean_correct=sum(r['clean_full_vocab_correct'] for r in rr),
                        full_vocab_post_correct=sum(r['post_full_vocab_correct'] for r in rr)))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--inputs',type=Path,default=Path('binding-shortcuts/data/inputs.json'))
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('results'))
    p.add_argument('--batch',type=int,default=12)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--validate-data',action='store_true')
    p.add_argument('--screen-only',action='store_true')
    a=p.parse_args()
    cfg=json.loads((a.assets/'config.json').read_text())
    tok=Tokenizer.from_file(str(a.assets/'tokenizer.json'))
    orig,panel=load_inputs(a.inputs,tok)
    if a.validate_data:
        print(len(orig),'archived queries and',len(panel),'validated counterfactual prompts')
        return
    assert a.batch%2==0
    a.out.mkdir(parents=True,exist_ok=True)
    opts=ort.SessionOptions();opts.intra_op_num_threads=a.threads;opts.enable_cpu_mem_arena=False;opts.enable_mem_pattern=False
    with tempfile.TemporaryDirectory(prefix='gemma-reverse-') as tmp:
        edit=Path(tmp)/'reverse.onnx'
        print('building all-head reverse-path graph',flush=True)
        build(a.assets/'model.onnx',edit,cfg)
        gc.collect()
        print('loading model',flush=True)
        sess=ort.InferenceSession(str(edit),sess_options=opts,providers=['CPUExecutionProvider'])
        edit.unlink()
        acts=panels_activation(sess,cfg,panel,a.batch)
        writer,detail=writer_screen(panel,acts)
        datawrite(a.out/'writer_screen.csv',writer)
        datawrite(a.out/'writer_counterfactual.json',detail)
        print('writer screen complete',flush=True)
        reader,logits,_=archived_attention(sess,cfg,orig,a.batch)
        datawrite(a.out/'reader_screen.csv',reader)
        shortlist=choose(writer,reader)
        datawrite(a.out/'shortlist.json',shortlist)
        print('reader screen complete',flush=True)
        local=verify_writer_local(sess,cfg,panel,acts,shortlist)
        datawrite(a.out/'local_writer_edge.csv',local)
        del acts
        print('writer edge verification complete',flush=True)
        if not a.screen_only:
            rows=effect(sess,cfg,orig,logits,shortlist,a.out)
            datawrite(a.out/'causal_trials.csv',rows)
            datawrite(a.out/'causal_summary.csv',summarize(rows))
        del sess

if __name__=='__main__': main()
