"""Exact frozen-norm direct logit attribution and a Q-only swap in Gemma 3 270M."""
import argparse,csv,gc,json
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP, numpy_helper as NH
import onnxruntime as ort

L=(11,12,15)

def build(src,dst,cfg,digit_vocab):
    m=onnx.load(str(src),load_external_data=False)
    g=m.graph; nodes={n.name:n for n in g.node}; init={n.name:n for n in g.initializer}
    A=lambda name: NH.to_array(init[name])
    def tap(name,sh):
        if not any(x.name==name for x in g.output): g.output.append(H.make_tensor_value_info(name,TP.FLOAT,sh))
        return name
    B,T,C,D,Q='B','T',cfg['hidden_size'],cfg['head_dim'],cfg['num_attention_heads']
    lm=g.node[-1]
    assert lm.name=='/lm_head/MatMul' and lm.op_type=='MatMul'
    W=A(lm.input[1])[:,digit_vocab].copy()
    norm=nodes['/model/norm/Mul_1']
    assert lm.input[0]==norm.output[0]
    final_gamma=A(norm.input[1]).copy()
    lm.input[0]='chosen_last_hidden'
    g.node.insert(len(g.node)-1,H.make_node('GatherND',[norm.output[0],'last_indices'],[lm.input[0]]))
    g.input.append(H.make_tensor_value_info('last_indices',TP.INT64,[B,2]))
    del g.output[:]
    tap('logits',[B,cfg['vocab_size']])
    manifest={'final':tap(nodes['/model/norm/Cast'].output[0],[B,T,C]),
              'final_inv':tap(nodes['/model/norm/Div'].output[0],[B,T,1]),
              'embed':tap(nodes['/model/layers.0/input_layernorm/Cast'].input[0],[B,T,C])}
    branches={}
    for l in range(cfg['num_hidden_layers']):
        p=f'/model/layers.{l}'
        att=nodes[p+'/post_attention_layernorm/Mul_1']
        mlp=nodes[p+'/post_feedforward_layernorm/Mul_1']
        assert nodes[p+'/Add'].input[1]==att.output[0] and nodes[p+'/Add_1'].input[1]==mlp.output[0]
        branches[l]=(tap(att.output[0],[B,T,C]),tap(mlp.output[0],[B,T,C]))
    selected={}
    for l in L:
        p=f'/model/layers.{l}'; a=p+'/self_attn'
        out=nodes[a+'/o_proj/MatMul']; value_op=nodes[a+'/MatMul_1']
        assert out.op_type==value_op.op_type=='MatMul'
        gamma=A(nodes[p+'/post_attention_layernorm/Mul_1'].input[1]).copy()
        inv=tap(nodes[p+'/post_attention_layernorm/Div'].output[0],[B,T,1])
        W_o=A(out.input[1]).copy()
        assert W_o.shape==(Q*D,C)
        prob=tap(nodes[a+'/Softmax'].output[0],[B,Q,T,T])
        v=tap(value_op.input[1],[B,Q,T,D])
        heads=tap(out.input[0],[B,T,Q*D])
        selected[l]=dict(gamma=gamma,inv=inv,W=W_o,p=prob,v=v,heads=heads)
    qk=nodes['/model/layers.11/self_attn/MatMul']
    assert qk.op_type=='MatMul'
    q=tap(qk.input[0],[B,Q,T,D]);k=tap(qk.input[1],[B,Q,D,T])
    qk.input[0]='query_after_patch'
    index=next(i for i,n in enumerate(g.node) if n.name==qk.name)
    g.node.insert(index,H.make_node('Where',['q_enable','q_value',q],[qk.input[0]]))
    g.input.extend([H.make_tensor_value_info('q_enable',TP.BOOL,[B,Q,T,1]),H.make_tensor_value_info('q_value',TP.FLOAT,[B,1,1,D])])
    qpost=tap(qk.input[0],[B,Q,T,D])
    score=tap(qk.output[0],[B,Q,T,T])
    onnx.save(m,str(dst))
    return W,final_gamma,manifest,branches,selected,(q,k,qpost,score)

class Experiment:
    def __init__(self,sess,cfg,state,vocab):
        self.sess,self.cfg,self.state=sess,cfg,state
        self.vocab=vocab; self.vmap={x:j for j,x in enumerate(vocab)}
    def setup(self,recs):
        cfg=self.cfg
        B,T=len(recs),max(len(r['ids']) for r in recs)
        i=np.arange(B); ends=np.array([len(r['ids'])-1 for r in recs])
        idx=np.full((B,T),cfg['pad_token_id'],np.int64); mask=np.zeros_like(idx)
        for j,r in enumerate(recs):
            n=len(r['ids']); idx[j,:n]=r['ids']; mask[j,:n]=1
        g=dict(input_ids=idx,attention_mask=mask,last_indices=np.column_stack([i,ends]))
        H,D=cfg['num_attention_heads'],cfg['head_dim']
        for n in self.sess.get_inputs():
            if n.name.startswith('past_key_values.'):
                g[n.name]=np.zeros((B,cfg['num_key_value_heads'],0,D),np.float32)
        g.update(q_enable=np.zeros((B,H,T,1),bool),q_value=np.zeros((B,1,1,D),np.float32))
        s=np.array([r['target_slot'] for r in recs])
        did=np.array([r['digit_ids'] for r in recs])
        key=np.array([r['key_positions'] for r in recs])
        return g,i,ends,key,did,s

    def attribute(self,recs):
        W,gamma,manifest,branches,sub,qk=self.state
        f,i,e,key,did,s=self.setup(recs)
        a,b=did[i,s],did[i,1-s]
        key_req,key_riv=key[i,s],key[i,1-s]
        reads=list(dict.fromkeys(['logits',*manifest.values(),
               *[v for pair in branches.values() for v in pair],
               *[m[k] for m in sub.values() for k in ('inv','p','v','heads')]]))
        r=dict(zip(reads,self.sess.run(reads,f)))
        logits=r['logits']; full=logits[i,a]-logits[i,b]
        w=(W[:,[self.vmap[x] for x in a]]-W[:,[self.vmap[x] for x in b]]).T
        w=w*gamma*r[manifest['final_inv']][i,e]
        proj=lambda v:(v*w).sum(-1)
        v0=r[manifest['embed']][i,e]; final=r[manifest['final']][i,e]
        decomp={'embedding':proj(v0)}
        reconstructed=v0.copy()
        for l,(att,mlp) in branches.items():
            va,vm=r[att][i,e],r[mlp][i,e]
            reconstructed+=va
            reconstructed+=vm
            decomp[f'L{l}_attn']=proj(va);decomp[f'L{l}_mlp']=proj(vm)
        re=float(np.max(np.abs(final-reconstructed)))
        err=float(np.max(np.abs(sum(decomp.values())-full)))
        assert re<3e-4 and err<1e-4,(re,err)
        parts={}
        for l,m in sub.items():
            actual=r[m['heads']][i,e]
            D=self.cfg['head_dim']; H=self.cfg['num_attention_heads']
            weight=m['W'].reshape(H,D,-1)
            act=actual.reshape(len(i),H,D)
            p=r[m['p']][i,:,e,:]; values=r[m['v']]
            np.testing.assert_allclose(np.einsum('bht,bhtd->bhd',p,values),act,atol=1e-5,rtol=1e-5)
            together=[]
            for h in range(H):
                sc=r[m['inv']][i,e]*m['gamma']
                vector=(act[:,h]@weight[h])*sc
                htot=proj(vector); together.append(htot); parts[f'L{l}H{h}']=htot
                for role,k in [('target',key_req),('rival',key_riv),('colon',e-1)]:
                    vv=values[i,h,k]*(p[i,h,k,None])
                    parts[f'L{l}H{h}_{role}']=proj((vv@weight[h])*sc)
                parts[f'L{l}H{h}_non_digit']=htot-parts[f'L{l}H{h}_target']-parts[f'L{l}H{h}_rival']
            np.testing.assert_allclose(sum(together),decomp[f'L{l}_attn'],atol=2e-5,rtol=1e-5)
        parts['L15_colon']=sum(parts[f'L15H{h}_colon'] for h in range(self.cfg['num_attention_heads']))
        parts['named_heads_plus_colon']=sum(parts[c] for c in ('L11H2','L11H3','L12H1','L15_colon'))
        parts['remaining_writes']=full-parts['named_heads_plus_colon']
        sources={'clean_margin':full,'top_correct':logits.argmax(1)==a,**decomp,**parts}
        return [{**flat_record(x),**{k:v[j].item() for k,v in sources.items()}} for j,x in enumerate(recs)],re,err

    def query(self,recs):
        _,_,_,_,sub,(q,k,qpost,score)=self.state
        feed,i,e,key,did,s=self.setup(recs)
        a,b=did[i,s],did[i,1-s]; target,rival=key[i,s],key[i,1-s]
        p=sub[11]['p']
        reads=['logits',q,k,qpost,score,p,sub[11]['v']]
        orig=dict(zip(reads,self.sess.run(reads,feed)))
        head=2; peer=i^1
        assert np.all(e==e[peer]) and np.all(key==key[peer])
        q_orig=orig[q][i,head,e]
        kp=lambda raw:raw.transpose(0,1,3,2)
        kc=kp(orig[k])
        np.testing.assert_array_equal(kc[i,head,key[:,0]],kc[peer,head,key[:,0]])
        np.testing.assert_array_equal(kc[i,head,key[:,1]],kc[peer,head,key[:,1]])
        feed['q_enable'][i,head,e,0]=True
        def get(order):
            feed['q_value'][:,0,0]=q_orig[order]
            result=dict(zip(reads,self.sess.run(reads,feed)))
            np.testing.assert_array_equal(result[k],orig[k])
            np.testing.assert_array_equal(result[sub[11]['v']],orig[sub[11]['v']])
            np.testing.assert_array_equal(result[qpost],np.where(feed['q_enable'],feed['q_value'],orig[q]))
            np.testing.assert_array_equal(result[p][:,[0,1,3]],orig[p][:,[0,1,3]])
            np.testing.assert_allclose(result[score][i,head,e,target],np.einsum('bd,bd->b',q_orig[order],kc[i,head,target]),atol=1e-5)
            return result
        identity=get(i)
        np.testing.assert_array_equal(identity['logits'],orig['logits'])
        swapped=get(peer)
        def extract(r):
            z=r['logits']; origscore=r[score]
            return z[i,a]-z[i,b],origscore[i,head,e,target]-origscore[i,head,e,rival],z.argmax(1)==a,z.argmax(1)==b,
        base_m,base_q,base_c,_=extract(orig)
        patch_m,patch_q,patch_c,patch_r=extract(swapped)
        peer_expected=orig[score][peer,head,e,target]-orig[score][peer,head,e,rival]
        d=float(np.max(np.abs(peer_expected-patch_q)))
        assert d<1e-5,d
        return [{**flat_record(x),'clean_margin':float(base_m[j]),'patch_margin':float(patch_m[j]),
                 'clean_target_minus_rival_qk':float(base_q[j]),'patched_target_minus_rival_qk':float(patch_q[j]),
                 'clean_top_correct':bool(base_c[j]),'patched_top_correct':bool(patch_c[j]),
                 'patched_top_rival':bool(patch_r[j]),'fixed_key_full_array_exact':True} for j,x in enumerate(recs)],d

def flat_record(x):
    return {'lang':x.get('lang','en'),'note_id':x['note_id'],'target_slot':x['target_slot'],
            'drug':x.get('drug',''),'target_digit_id':x['digit_ids'][x['target_slot']],'rival_digit_id':x['digit_ids'][1-x['target_slot']]}

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def summarize_attribution(rows):
    names=('L11H2','L11H3','L12H1')
    cols=['clean_margin','top_correct',*[k for c in names for k in [c,c+'_target',c+'_rival',c+'_non_digit']],
          'L15_colon','named_heads_plus_colon','remaining_writes']
    return {nm:{c:float(np.mean([r[c] for r in rr])) for c in cols}
          for nm,rr in [('all',rows),('first target',[r for r in rows if r['target_slot']==0]),
             ('second target',[r for r in rows if r['target_slot']==1]),
             ('clean greedy hit',[r for r in rows if r['top_correct']]),
             ('clean greedy miss',[r for r in rows if not r['top_correct']])]}

def summarize_query(rows):
    v={}
    for lang in sorted({r['lang'] for r in rows}):
        rr=[r for r in rows if r['lang']==lang]
        a=np.array([r['clean_target_minus_rival_qk'] for r in rr]); b=np.array([r['patched_target_minus_rival_qk'] for r in rr])
        m=np.array([r['patch_margin']-r['clean_margin'] for r in rr])
        pairs=list(zip(rr[::2],rr[1::2]))
        assert all(u['note_id']==v['note_id'] for u,v in pairs)
        clean_pair=[(u,v) for u,v in pairs if u['clean_top_correct'] and v['clean_top_correct']]
        v[lang]={'n_prompts':len(rr),'n_notes':len(pairs),'mean_qk_shift':float((b-a).mean()),
          'qk_toward_rival':int((b<a).sum()),'clean_target_ranked_higher':int((a>0).sum()),
          'patched_target_ranked_higher':int((b>0).sum()),'target_to_rival_rank_flip':int(((a>0)&(b<0)).sum()),
          'both_query_ranks_flip':sum(u['clean_target_minus_rival_qk']>0 and v['clean_target_minus_rival_qk']>0 and u['patched_target_minus_rival_qk']<0 and v['patched_target_minus_rival_qk']<0 for u,v in pairs),
          'clean_top_correct':sum(r['clean_top_correct'] for r in rr),'patched_top_correct':sum(r['patched_top_correct'] for r in rr),
          'clean_both_top_correct':len(clean_pair),'clean_both_then_both_rival':sum(u['patched_top_rival'] and v['patched_top_rival'] for u,v in clean_pair),
          'mean_logit_margin_shift':float(m.mean()),'margin_toward_rival':int((m<0).sum())}
    return v

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--extra-query',type=Path);p.add_argument('--reference',type=Path)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--stage1-marker',type=Path)
    p.add_argument('--threads',type=int,default=5);p.add_argument('--batch',type=int,default=8)
    a=p.parse_args(); assert a.batch%2==0
    a.out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((a.assets/'config.json').read_text())
    rows=json.loads(a.inputs.read_text())
    extra=json.loads(a.extra_query.read_text()) if a.extra_query else []
    for group in (rows,extra):
        assert len(group)%2==0
        for u,v in zip(group[::2],group[1::2]):
            assert u['note_id']==v['note_id'] and u['target_slot']!=v['target_slot'] and u['key_positions']==v['key_positions']
            assert len(u['ids'])==len(v['ids']) and sum(x!=y for x,y in zip(u['ids'],v['ids']))>=1
            q=u['key_positions'][-1]
            assert u['ids'][:q+1]==v['ids'][:q+1]
    vocab=sorted({d for x in rows for d in x['digit_ids']})
    path=a.out/'readout-query-tmp.onnx'
    opts=ort.SessionOptions(); opts.intra_op_num_threads=a.threads;opts.enable_cpu_mem_arena=False;opts.enable_mem_pattern=False
    try:
        state=build(a.assets/'model.onnx',path,cfg,vocab);gc.collect()
        print('Graph built',flush=True)
        sess=ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])
        path.unlink(); exp=Experiment(sess,cfg,state,vocab)
        rows_out=[]; re=err=0.
        for start in range(0,len(rows),a.batch):
            o,e1,e2=exp.attribute(rows[start:start+a.batch]); rows_out.extend(o);re=max(re,e1);err=max(err,e2)
        referr=None
        if a.reference:
            ref={(r['note_id'],int(r['target_slot'])):r for r in csv.DictReader(a.reference.open()) if r['condition']=='clean'}
            referr=max(abs(r['clean_margin']-float(ref[r['note_id'],r['target_slot']]['margin'])) for r in rows_out)
            assert referr<1e-4,referr
        result={'max_resid_reconstruction_abs_error':re,'max_logit_decomposition_abs_error':err,'prior_same_prompt_max_abs_error':referr,**summarize_attribution(rows_out)}
        write_csv(a.out/'readout_per_prompt.csv',rows_out)
        (a.out/'readout_summary.json').write_text(json.dumps(result,indent=2))
        if a.stage1_marker: a.stage1_marker.touch()
        print('Readout complete',json.dumps(result),flush=True)
        qo=[]; qerr=0.
        for group in ([{**r,'lang':'en-original'} for r in rows],extra):
            for start in range(0,len(group),a.batch):
                data,d=exp.query(group[start:start+a.batch]); qo.extend(data);qerr=max(qerr,d)
        summ={'max_qk_vs_opposite_donor_with_same_digit_keys':qerr,**summarize_query(qo)}
        write_csv(a.out/'query_per_prompt.csv',qo)
        (a.out/'query_summary.json').write_text(json.dumps(summ,indent=2))
        print('Query complete',json.dumps(summ),flush=True)
    finally:
        path.unlink(missing_ok=True)

if __name__=='__main__': main()
