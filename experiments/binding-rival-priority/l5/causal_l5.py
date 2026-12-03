"""Remove L5 attention writes only at medicine names and measure L10H3 raw QK."""
import argparse
import csv
import gc
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import TensorProto as T, helper as H, numpy_helper as NH
import onnxruntime as ort

S=5
L=10
HEAD=3
VIEWS=('clean','L10_direct_all','L10_direct_H0','L5_causal_all','L5_causal_H0_frozen',
       'L5_causal_H0_renormalized')

def graph(source,destination,cfg):
    m=onnx.load(str(source),load_external_data=False)
    g=m.graph; n=g.node
    stem=f'/model/layers.{S}/'
    end=f'/model/layers.{L}/'
    read=next(x for x in n if x.name==end+'self_attn/MatMul')
    q,k=tuple(read.input)
    raw_score=read.output[0]
    while n[-1].output[0]!=raw_score:
        n.pop()
    byname={x.name:x for x in n}
    parent={o:x for x in n for o in x.output}
    width=cfg['hidden_size']; dh=cfg['head_dim']; d=dh*cfg['num_attention_heads']
    op=byname[stem+'self_attn/o_proj/MatMul']
    pre=op.input[0]
    reshape=parent[pre]
    transpose=parent[reshape.input[0]]
    assert reshape.op_type=='Reshape' and transpose.op_type=='Transpose'
    assert list(next(a.ints for a in transpose.attribute if a.name=='perm'))==[0,2,1,3]
    w=next(a for a in g.initializer if a.name==op.input[1])
    W=NH.to_array(w)
    assert W.shape==(d,width)
    W0=W[:dh].astype(np.float64,copy=True)
    raw_o=op.output[0]
    assert byname[stem+'post_attention_layernorm/Cast'].input[0]==raw_o
    new_pre='pre_o_selected'
    op.input[0]=new_pre
    n.insert(next(i for i,x in enumerate(n) if x.name==op.name),
             H.make_node('Where',['pre_zero_mask','value_zero',pre],[new_pre],name='RemoveH0PreOAtNames'))
    add=byname[stem+'Add']
    wri=next(x for x in add.input if '/post_attention_layernorm/' in x)
    wi=list(add.input).index(wri)
    new_post='post_attention_selected_write'
    add.input[wi]=new_post
    n.insert(next(i for i,x in enumerate(n) if x.name==add.name),
             H.make_node('Where',['l5_replace_mask','l5_replace_values',wri],[new_post],name='ReplacePostNormL5AttentionAtNames'))
    norm=byname[end+'input_layernorm/Cast']
    res=norm.input[0]
    assert res==f'/model/layers.{L-1}/Add_1_output_0'
    res_selected='l10_resid_selected'
    norm.input[0]=res_selected
    n.insert(next(i for i,x in enumerate(n) if x.name==norm.name),
             H.make_node('Where',['l10_replace_mask','l10_replace_values',res],[res_selected],name='ReplaceResidPreL10AtNames'))
    del g.output[:]
    g.initializer.append(NH.from_array(np.array(HEAD,np.int64),'selected_query_head'))
    g.initializer.append(NH.from_array(np.array(0,np.float32),'value_zero'))
    def info(name,dtype,sh): return H.make_tensor_value_info(name,dtype,sh)
    for label,typ,shape in [
        ('key_index',T.INT64,['B','K',2]),('query_index',T.INT64,['B',2]),('score_index',T.INT64,['B','K',3]),
        ('pre_zero_mask',T.BOOL,['B','S',d]),
        ('l5_replace_mask',T.BOOL,['B','S',1]),('l5_replace_values',T.FLOAT,['B','S',width]),
        ('l10_replace_mask',T.BOOL,['B','S',1]),('l10_replace_values',T.FLOAT,['B','S',width]),
    ]:
        g.input.append(info(label,typ,shape))
    for raw,tag in [(q,'q'),(k,'k'),(raw_score,'score')]:
        h=f'intervention_head_{tag}'
        n.append(H.make_node('Gather',[raw,'selected_query_head'],[h],axis=1))
        if tag=='k':
            result=f'{h}_transpose'
            n.append(H.make_node('Transpose',[h],[result],perm=[0,2,1]))
            h=result
        ix={'q':'query_index','k':'key_index','score':'score_index'}[tag]
        sh={'q':['B',dh],'k':['B','K',dh],'score':['B','K']}[tag]
        n.append(H.make_node('GatherND',[h,ix],[f'actual_{tag}']))
        g.output.append(info(f'actual_{tag}',T.FLOAT,sh))
    for raw,label,wid in [(pre,'clean_pre_o_at_names',d),(raw_o,'raw_o_at_names',width),
                          (wri,'normalized_write_at_names',width),(res,'resid_pre10_at_names',width)]:
        n.append(H.make_node('GatherND',[raw,'key_index'],[label]))
        g.output.append(info(label,T.FLOAT,['B','K',wid]))
    for raw,label,wid in [(pre,'pre_before',d),(new_pre,'pre_after',d),(wri,'l5_before',width),
                          (new_post,'l5_after',width),(res,'l10_before',width),(res_selected,'l10_after',width)]:
        n.append(H.make_node('Identity',[raw],[label]))
        g.output.append(info(label,T.FLOAT,['B','S',wid]))
    used={u for node in n for u in node.input}
    for collection in (g.initializer,g.input):
        for i in reversed(range(len(collection))):
            if collection[i].name not in used: del collection[i]
    onnx.save(m,str(destination))
    return W0,dict(L5_pre_o=pre,L5_raw_O=raw_o,L5_normalized=wri,L10_raw=res,
                   L10_Q_operand=q,L10_K_operand=k,L10_score=raw_score,head=HEAD)

def prepare(sess,cfg,examples):
    lens=np.array([len(r['ids']) for r in examples],np.int64)
    b=len(lens); width=int(max(lens)); i=np.arange(b,dtype=np.int64)
    ids=np.full((b,width),cfg['pad_token_id'],np.int64)
    pos=np.zeros_like(ids); m=np.zeros_like(ids)
    for j,r in enumerate(examples):
        ids[j,:lens[j]]=r['ids'];pos[j,:lens[j]]=np.arange(lens[j]);m[j,:lens[j]]=1
    keys=np.array([sum(r['source_token_positions'][:2],[]) for r in examples],np.int64)
    assert keys.shape[1] in (2,6)
    cue=np.array([r['key_positions'][0] for r in examples],np.int64)
    ki=np.broadcast_to(i[:,None],keys.shape)
    h=cfg['head_dim']; f=cfg['hidden_size']; d=h*cfg['num_attention_heads']
    inp=dict(input_ids=ids,position_ids=pos,attention_mask=m,key_index=np.stack([ki,keys],-1),
             query_index=np.column_stack([i,cue]),score_index=np.stack([ki,np.broadcast_to(cue[:,None],keys.shape),keys],-1),
             pre_zero_mask=np.zeros((b,width,d),bool),l5_replace_mask=np.zeros((b,width,1),bool),
             l5_replace_values=np.zeros((b,width,f),np.float32),l10_replace_mask=np.zeros((b,width,1),bool),
             l10_replace_values=np.zeros((b,width,f),np.float32))
    for node in sess.get_inputs():
        if node.name.startswith('past_key_values.'):
            inp[node.name]=np.zeros((b,cfg['num_key_value_heads'],0,h),np.float32)
    return {x.name:inp[x.name] for x in sess.get_inputs()},ki,keys

def norms(raw,normalized,eps):
    raw=raw.astype(np.float64); normalized=normalized.astype(np.float64)
    observed=np.divide(normalized,raw,out=np.full_like(raw,np.nan),where=raw!=0)
    rms=np.sqrt(np.mean(raw**2,axis=-1,keepdims=True)+eps)
    gamma=np.nanmedian((observed*rms).reshape(-1,raw.shape[-1]),axis=0)
    g=np.where(raw==0,gamma/rms,observed)
    assert np.isfinite(g).all() and np.max(np.abs(raw*g-normalized))<1e-8
    return g

def reduce_name(a):
    return a.reshape(len(a),2,a.shape[1]//2).mean(-1)

def dot(q,k):
    return np.einsum('bd,bkd->bk',q.astype(np.float64),k.astype(np.float64))

def numerical_runs(sess,cfg,W0,rows):
    feed,ki,keys=prepare(sess,cfg,rows)
    base=['actual_q','actual_k','actual_score']
    fields=base+['clean_pre_o_at_names','raw_o_at_names','normalized_write_at_names','resid_pre10_at_names']
    d=dict(zip(fields,sess.run(fields,feed)))
    q0,k0=d['actual_q'],d['actual_k']
    s0=d['actual_score']
    raw=d['raw_o_at_names']; w=d['normalized_write_at_names']; resid=d['resid_pre10_at_names']
    head0=(d['clean_pre_o_at_names'][...,:cfg['head_dim']].astype(np.float64)@W0)*norms(raw,w,cfg['rms_norm_eps'])
    head0=head0.astype(np.float32)
    audit={}
    def write(spec,tag,v):
        spec[f'{tag}_replace_mask']=spec[f'{tag}_replace_mask'].copy()
        spec[f'{tag}_replace_values']=spec[f'{tag}_replace_values'].copy()
        spec[f'{tag}_replace_mask'][ki,keys,0]=True
        spec[f'{tag}_replace_values'][ki,keys]=v
    output={}
    for view in VIEWS:
        spec=feed.copy()
        changed=None
        if view=='clean':
            post=d
        else:
            if view=='L10_direct_all': write(spec,'l10',resid-w); changed='l10'
            if view=='L10_direct_H0': write(spec,'l10',resid-head0); changed='l10'
            if view=='L5_causal_all': write(spec,'l5',np.zeros_like(w)); changed='l5'
            if view=='L5_causal_H0_frozen': write(spec,'l5',w-head0); changed='l5'
            if view=='L5_causal_H0_renormalized':
                spec['pre_zero_mask']=spec['pre_zero_mask'].copy()
                spec['pre_zero_mask'][ki,keys,:cfg['head_dim']]=True
                changed='pre'
            pair=[f'{changed}_before',f'{changed}_after']
            f=base+pair
            post=dict(zip(f,sess.run(f,spec)))
            if changed=='pre':
                mask=spec['pre_zero_mask']
                expected=np.where(mask,0.,post[pair[0]])
                assert np.count_nonzero(mask)==keys.size*cfg['head_dim']
            else:
                mask=spec[f'{changed}_replace_mask']
                expected=np.where(mask,spec[f'{changed}_replace_values'],post[pair[0]])
                assert np.count_nonzero(mask)==keys.size
            assert np.array_equal(expected,post[pair[1]]),(view,float(np.max(np.abs(expected-post[pair[1]]))))
        q,k,s=post['actual_q'],post['actual_k'],post['actual_score']
        # One-sided differences and bilinear interaction; use the actual untouched opposite operands.
        dk=dot(q0,k.astype(np.float64)-k0)
        dq=dot(q.astype(np.float64)-q0,k0)
        ii=dot(q.astype(np.float64)-q0,k.astype(np.float64)-k0)
        ss=s.astype(np.float64)-s0
        err=float(np.max(np.abs(dk+dq+ii-ss)))
        graph_err=float(np.max(np.abs(dot(q,k)-s)))
        assert max(err,graph_err)<2e-5,(view,err,graph_err)
        if view.startswith('L10'):
            assert np.array_equal(q,q0) and not dq.any() and not ii.any(),view
        audit[view]=dict(max_dot_error=graph_err,max_bilinear_delta_recon_error=err,exact_mask_scope_verified=changed is not None)
        output[view]=(s,dk,dq,ii,ss)
    return output,audit

def refs(reference):
    allheads={}; h0={}; archived_clean={}
    p=reference/'results'/'per_prompt.csv'
    h=reference/'L5_heads'/'per_head.csv'
    assert p.is_file() and h.is_file(),(p,h)
    for r in csv.DictReader(p.open()):
        if r['view']=='K_factual_fixed_Q':
            scores=np.array([float(r['owner_score']),float(r['rival_raw_score'])],np.float64)
            archived_clean[r['id']]=archived_clean.get(r['id'],np.zeros(2,np.float64))+scores
            if r['component']=='L5_attention':
                allheads[r['id']]=tuple(-scores)
    for r in csv.DictReader(h.open()):
        if r['view']=='K' and int(r['head'])==0:
            h0[r['id']]=(-float(r['owner_score']),-float(r['rival_raw_score']))
    assert len(allheads)==len(h0)==len(archived_clean)==128
    return allheads,h0,archived_clean

def stats(r):
    a=np.asarray(r,np.float64)
    return dict(mean=float(a.mean()),mean_abs=float(np.abs(a).mean()),median=float(np.median(a)),
                min=float(a.min()),max=float(a.max()),n_positive=int((a>0).sum()))

def summarize(rows,checks,hook):
    group=[]
    for l,c,v in sorted({(x['lang'],x['condition'],x['view']) for x in rows}):
        rr=[r for r in rows if (r['lang'],r['condition'],r['view'])==(l,c,v)]
        metrics=['clean_owner_raw','post_owner_raw','owner_fixed_Q_delta','owner_fixed_K_delta',
                 'owner_cross_term','owner_full_delta','frozen_pred_owner_delta']
        if c=='C':
            metrics+=['clean_margin','post_margin','fixed_Q_K_margin_delta','fixed_K_Q_margin_delta',
                      'cross_margin_delta','full_margin_delta','frozen_pred_margin_delta','fixed_Q_error_minus_pred']
        group.append(dict(lang=l,condition=c,view=v,n_notes=len(rr),
                          post_owner_ranks_higher=sum(r['post_margin']>0 for r in rr) if c=='C' else None,
                          metrics={k:stats([r[k] for r in rr]) for k in metrics}))
    audits={}
    for v in VIEWS:
        rec=[a[v] for a in checks]
        audits[v]=dict(max_dot_error=max(r['max_dot_error'] for r in rec),
                       max_bilinear_delta_recon_error=max(r['max_bilinear_delta_recon_error'] for r in rec),
                       exact_mask_scope_verified=all(r['exact_mask_scope_verified'] for r in rec) if v!='clean' else None)
    return dict(groups=group,checks=audits,n_rows=len(rows),hook=hook,
                clean_score_vs_archived_partition=max(a['clean']['max_clean_score_vs_archived_partition'] for a in checks),
                score='Mean raw pre-softmax L10H3 QK over equal owner vs rival name subwords, at first digit. A rival is future-masked; report only owner scores.',
                interpretation='L10_direct subtracts selected clean L5 write in L10 input residual at names, retaining all other earlier writes, and recomputes L10 norms and Q/K. L5_causal edits at layer 5 before later layers recompute; fixed-Q is readout isolation, not a separate forward pass. L5 H0 renormalized zeros its pre-output-projection slice; H0 frozen subtracts clean normalized head contribution without renormalizing L5.')

def save(out,rows,checks,hook):
    a=out/'summary.json.tmp'
    a.write_text(json.dumps(summarize(rows,checks,hook),ensure_ascii=False,indent=2)+'\n')
    a.replace(out/'summary.json')
    a=out/'per_note.csv.tmp'
    with a.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    a.replace(out/'per_note.csv')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--inputs',type=Path,default=Path('binding-shortcuts/data/inputs.json'))
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('results'))
    p.add_argument('--reference',type=Path,default=Path('binding-rival-priority/reference/readwrite/sources'))
    p.add_argument('--wait-for',type=Path,default=Path('binding-rival-priority/BEHAVIOR_DONE'))
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--only',choices=('A','C'))
    p.add_argument('--validate-data',action='store_true')
    a=p.parse_args()
    rows=[r for r in json.loads(a.inputs.read_text()) if r['condition'] in ('A','C') and r['query']==0]
    assert len(rows)==len({r['note_id'] for r in rows})==128
    allheads,h0,archived_clean=refs(a.reference)
    assert set(allheads)=={r['id'] for r in rows}
    for r in rows:
        lhs,rhs=r['source_token_positions'][:2]
        assert len(lhs)==len(rhs)==(3 if r['lang']=='bg' else 1)
        focal=r['key_positions'][0]
        assert max(lhs)<focal and (max(rhs)<focal if r['condition']=='C' else min(rhs)>focal)
    if a.validate_data:
        print('128 exact source-score rows validated')
        return
    if not a.wait_for.is_file():
        p.error(f'stage marker absent: {a.wait_for}')
    a.out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((a.assets/'config.json').read_text())
    opt=ort.SessionOptions();opt.intra_op_num_threads=a.threads;opt.enable_cpu_mem_arena=False;opt.enable_mem_pattern=False
    out=[]; checks=[]
    with tempfile.TemporaryDirectory(prefix='gemma-l5-check-') as tmp:
        dst=Path(tmp)/'l5.onnx'
        print('building intervention graph',flush=True)
        W0,hook=graph(a.assets/'model.onnx',dst,cfg)
        gc.collect()
        print('loading model',flush=True)
        ss=ort.InferenceSession(str(dst),sess_options=opt,providers=['CPUExecutionProvider'])
        dst.unlink()
        for c in ('C','A'):
            if a.only and c!=a.only:
                continue
            for l in ('en','bg'):
                selected=[r for r in rows if (r['condition'],r['lang'])==(c,l)]
                for j in range(0,len(selected),a.batch):
                    b=selected[j:j+a.batch]
                    run,audit=numerical_runs(ss,cfg,W0,b)
                    checks.append(audit)
                    clean=reduce_name(run['clean'][0])
                    archived_err=float(np.max(np.abs(clean-np.array([archived_clean[r['id']] for r in b]))))
                    audit['clean']['max_clean_score_vs_archived_partition']=archived_err
                    assert archived_err<3e-5,archived_err
                    for view,(surface,dk,dq,ii,ss0) in run.items():
                        now,k,q,xx,tt=map(reduce_name,(surface,dk,dq,ii,ss0))
                        for i,r in enumerate(b):
                            pred=(h0 if 'H0' in view else allheads)[r['id']] if view!='clean' else (0.,0.)
                            visible=c=='C'
                            def m(z):return float(z[i,0]-z[i,1]) if visible else None
                            pm=pred[0]-pred[1] if visible else None
                            out.append(dict(id=r['id'],lang=l,condition=c,view=view,n_name_subwords=len(r['source_token_positions'][0]),
                                            owner=r['mentions'][0]['drug'],rival=r['mentions'][1]['drug'],rival_visible=visible,
                                            clean_owner_raw=float(clean[i,0]),post_owner_raw=float(now[i,0]),
                                            owner_fixed_Q_delta=float(k[i,0]),owner_fixed_K_delta=float(q[i,0]),
                                            owner_cross_term=float(xx[i,0]),owner_full_delta=float(tt[i,0]),frozen_pred_owner_delta=pred[0],
                                            clean_rival_raw=float(clean[i,1]),post_rival_raw=float(now[i,1]),clean_margin=m(clean),post_margin=m(now),
                                            fixed_Q_K_margin_delta=m(k),fixed_K_Q_margin_delta=m(q),cross_margin_delta=m(xx),full_margin_delta=m(tt),
                                            frozen_pred_margin_delta=pm,fixed_Q_error_minus_pred=(m(k)-pm if visible else None)))
                    print(c,l,j+len(b),'/',len(selected),flush=True)
                save(a.out,out,checks,hook)
        del ss

if __name__=='__main__':main()
