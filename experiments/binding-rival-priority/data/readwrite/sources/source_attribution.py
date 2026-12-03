"""Frozen-norm, verified RoPE attribution of past residual writes to Gemma L10H3 QK."""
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

END=10
HEAD=3
WRITES=['embedding',*(f'L{l}_{b}' for l in range(END) for b in ('attention','mlp'))]
COMPONENTS=WRITES+['float32_residual_roundoff']


def make_graph(src,dst,cfg,split_layer=None):
    model=onnx.load(str(src),load_external_data=False)
    g=model.graph
    p=f'/model/layers.{END}/'
    att=p+'self_attn/'
    soft_score=next(x for x in g.node if x.name==att+'MatMul')
    q,k=tuple(soft_score.input)
    score=soft_score.output[0]
    while g.node[-1].output[0]!=score:
        g.node.pop()
    byname={n.name:n for n in g.node}
    qproj=byname[att+'q_proj/MatMul']
    kproj=byname[att+'k_proj/MatMul']
    assert qproj.input[0]==kproj.input[0]
    hdim, nh, nk, width=(cfg['head_dim'],cfg['num_attention_heads'],cfg['num_key_value_heads'],cfg['hidden_size'])
    assert nh%nk==0
    kvhead=HEAD//(nh//nk)
    weight={w.name:w for w in g.initializer}
    qW=NH.to_array(weight[qproj.input[1]])
    kW=NH.to_array(weight[kproj.input[1]])
    assert qW.shape==(width,nh*hdim) and kW.shape==(width,nk*hdim)
    qW=qW[:,HEAD*hdim:(HEAD+1)*hdim].astype(np.float64,copy=True)
    kW=kW[:,kvhead*hdim:(kvhead+1)*hdim].astype(np.float64,copy=True)
    raw10=byname[p+'input_layernorm/Cast'].input[0]
    assert raw10==f'/model/layers.{END-1}/Add_1_output_0'
    consumers={}
    for n in g.node:
        for i in n.input:
            consumers.setdefault(i,[]).append(n.name)
    def norm_exit(scope):
        candidates=[(n.name,y) for n in g.node if n.name.startswith(scope)
                    for y in n.output if any(not x.startswith(scope) for x in consumers.get(y,[]))]
        assert candidates,scope
        n,y=candidates[-1]
        return y,candidates
    qnorm,qn_audit=norm_exit(att+'q_norm/')
    knorm,kn_audit=norm_exit(att+'k_norm/')
    writes={'embedding':'/model/embed_tokens/Mul_output_0'}
    previous=writes['embedding']
    parents={y:n for n in g.node for y in n.output}
    def peel_cast(x):
        while x in parents and parents[x].op_type=='Cast':
            x=parents[x].input[0]
        return x
    for l in range(END):
        stem=f'/model/layers.{l}/'
        att_add=byname[stem+'Add']
        mlp_add=byname[stem+'Add_1']
        assert previous in [peel_cast(x) for x in att_add.input] and att_add.output[0] in [peel_cast(x) for x in mlp_add.input],(l,list(att_add.input),list(mlp_add.input))
        writes[f'L{l}_attention']=next(x for x in att_add.input if peel_cast(x)!=previous)
        writes[f'L{l}_mlp']=next(x for x in mlp_add.input if peel_cast(x)!=att_add.output[0])
        assert '/post_attention_layernorm/' in writes[f'L{l}_attention']
        assert '/post_feedforward_layernorm/' in writes[f'L{l}_mlp']
        previous=mlp_add.output[0]
    assert previous==raw10 and list(writes)==WRITES
    del g.output[:]
    def variable(name,dtype,sh):
        return H.make_tensor_value_info(name,dtype,sh)
    for name,sh in [('spots',['B','P',2]),('query_index',['B',2]),('key_index',['B','K',2]),('score_index',['B','K',3])]:
        g.input.append(variable(name,T.INT64,sh))
    for raw,tag in [(q,'q'),(k,'k'),(score,'score')]:
        h=f'sources_head_{tag}'
        g.node.append(H.make_node('Gather',[raw,'source_head'],[h],axis=1))
        if tag=='k':
            result=f'{h}_transpose'
            g.node.append(H.make_node('Transpose',[h],[result],perm=[0,2,1]))
            h=result
        ix={'q':'query_index','k':'key_index','score':'score_index'}[tag]
        sh={'q':['B',hdim],'k':['B','K',hdim],'score':['B','K']}[tag]
        g.node.append(H.make_node('GatherND',[h,ix],[f'actual_{tag}']))
        g.output.append(variable(f'actual_{tag}',T.FLOAT,sh))
    g.initializer.append(NH.from_array(np.array(HEAD,np.int64),'source_head'))
    captures={'resid10':raw10,'input_norm10':qproj.input[0],**writes}
    split=None
    if split_layer is not None:
        stem=f'/model/layers.{split_layer}/'
        wo=byname[stem+'self_attn/o_proj/MatMul']
        origin=wo.input[0]
        chain=parents[origin]
        transpose=parents[chain.input[0]]
        perm=next(a.ints for a in transpose.attribute if a.name=='perm')
        assert chain.op_type=='Reshape' and transpose.op_type=='Transpose' and list(perm)==[0,2,1,3]
        Wo=NH.to_array(weight[wo.input[1]])
        assert Wo.shape==(nh*hdim,width)
        Wo=Wo.reshape(nh,hdim,width).astype(np.float64,copy=True)
        assert wo.output[0]==byname[stem+'post_attention_layernorm/Cast'].input[0]
        captures['split_o_raw']=wo.output[0]
        captures['split_pre_o']=origin
        split=dict(layer=split_layer,Wo=Wo,layout={'o_proj':wo.name,'pre_o':origin,'transpose':transpose.name,'normalized_write':writes[f'L{split_layer}_attention']})
    for tag,raw in captures.items():
        g.node.append(H.make_node('GatherND',[raw,'spots'],[tag]))
        g.output.append(variable(tag,T.FLOAT,['B','P',nh*hdim if tag=='split_pre_o' else width]))
    rotary={'rope_cos':'/model/layers.0/self_attn/Unsqueeze_6_output_0',
            'rope_sin':'/model/layers.0/self_attn/Unsqueeze_7_output_0'}
    assert set(rotary.values()) <= set(consumers)
    for tag,raw,dim in [('q_proj',qproj.output[0],3),('k_proj',kproj.output[0],3),
                        ('q_norm',qnorm,4),('k_norm',knorm,4),*( (n,t,4) for n,t in rotary.items())]:
        g.node.append(H.make_node('Identity',[raw],[tag]))
        g.output.append(variable(tag,T.FLOAT,[None]*dim))
    used={y for n in g.node for y in n.input}
    for collection in (g.initializer,g.input):
        for i in reversed(range(len(collection))):
            if collection[i].name not in used: del collection[i]
    onnx.save(model,str(dst))
    audit=dict(q_score_input=q,k_score_input=k,score=score,q_norm_exit=qn_audit,k_norm_exit=kn_audit,
               q_proj=qproj.name,k_proj=kproj.name,residual_writes=writes,rotary_tables=rotary,q_head=HEAD,kv_head=kvhead)
    return qW,kW,audit,split


def feed(sess,cfg,examples):
    lens=np.array([len(r['ids']) for r in examples],np.int64)
    n=len(lens); width=int(max(lens)); i=np.arange(n,dtype=np.int64)
    ids=np.full((n,width),cfg['pad_token_id'],np.int64)
    m=np.zeros_like(ids); p=np.zeros_like(ids)
    for j,r in enumerate(examples):
        ids[j,:lens[j]]=r['ids'];m[j,:lens[j]]=1;p[j,:lens[j]]=np.arange(lens[j])
    key=np.array([sum(r['source_token_positions'][:2],[]) for r in examples],np.int64)
    assert key.shape[1] in (2,6)
    cue=np.array([r['key_positions'][0] for r in examples],np.int64)
    spots=np.column_stack([key,cue])
    bi=np.broadcast_to(i[:,None],spots.shape)
    ki=np.broadcast_to(i[:,None],key.shape)
    data=dict(input_ids=ids,position_ids=p,attention_mask=m,spots=np.stack([bi,spots],axis=-1),
              query_index=np.column_stack([i,cue]),key_index=np.stack([ki,key],axis=-1),
              score_index=np.stack([ki,np.broadcast_to(cue[:,None],key.shape),key],axis=-1))
    for inp in sess.get_inputs():
        if inp.name.startswith('past_key_values.'):
            data[inp.name]=np.zeros((n,cfg['num_key_value_heads'],0,cfg['head_dim']),np.float32)
    return {x.name:data[x.name] for x in sess.get_inputs()},spots


def frozen_gain(raw,normalized,eps):
    """Observe elementwise raw-to-normalized ratio; fill exact-zero coordinates using shared gamma."""
    raw,normalized=[np.asarray(z,np.float64) for z in (raw,normalized)]
    assert raw.shape==normalized.shape
    rms=np.sqrt(np.mean(raw**2,axis=-1,keepdims=True)+eps)
    observed=np.divide(normalized,raw,out=np.full_like(raw,np.nan),where=raw!=0)
    all_obs=(observed*rms).reshape(-1,raw.shape[-1])
    gamma=np.nanmedian(all_obs,axis=0)
    assert np.isfinite(gamma).all()
    checked=gamma/rms
    err=float(np.nanmax(np.abs(checked*raw-normalized)))
    gain=np.where(raw==0,checked,observed)
    assert np.isfinite(gain).all()
    return gain,err,int((raw==0).sum())


def norm_select(x,pos,head,heads,seq):
    i=np.zeros(len(pos),dtype=int) if x.shape[0]==1 else np.arange(len(pos))
    assert x.ndim==4
    if x.shape[1:3]==(heads,seq):
        return x[i,head,pos] if pos.ndim==1 else x[i[:,None],head,pos]
    assert x.shape[1:3]==(seq,heads),(x.shape,heads,seq)
    return x[i,pos,head] if pos.ndim==1 else x[i[:,None],pos,head]


def rotate(x,cos,sin,interleaved=False):
    if interleaved:
        turned=np.stack([-x[...,1::2],x[...,::2]],axis=-1).reshape(x.shape)
    else:
        left,right=np.split(x,2,axis=-1)
        turned=np.concatenate([-right,left],axis=-1)
    return x*cos+turned*sin


def rope(pos,width,base,interleaved=False):
    exponent=np.arange(0,width,2,dtype=np.float32)/width
    inv_freq=(1.0/(base**exponent)).astype(np.float32)
    th=pos[...,None].astype(np.float32)*inv_freq
    phase=np.repeat(th,2,axis=-1) if interleaved else np.concatenate([th,th],axis=-1)
    return np.cos(phase).astype(np.float64),np.sin(phase).astype(np.float64)


def scaled_fit(projected,reference):
    div=np.sum(projected*projected,axis=-1,keepdims=True)
    assert np.all(div>0)
    scale=np.sum(projected*reference,axis=-1,keepdims=True)/div
    err=np.max(np.abs(projected*scale-reference))
    return scale,float(err)


def decompose(d,spots,seq,qW,kW,cfg,variant=None,split=None):
    n=len(spots); h=cfg['head_dim']; idx=np.arange(n); nd,cue=spots[:,:-1],spots[:,-1]
    kvhead=HEAD//(cfg['num_attention_heads']//cfg['num_key_value_heads'])
    eps=cfg['rms_norm_eps']
    x=d['resid10']
    w=np.stack([d[c] for c in WRITES],axis=-2).astype(np.float64)  # B,2*subwords+1,21,640
    serial=d[WRITES[0]].copy()
    for c in WRITES[1:]:
        serial=np.add(serial,d[c],dtype=np.float32)
    replay=float(np.max(np.abs(serial-x)))
    assert replay<1e-5,(replay,float(np.max(np.abs(x))))
    roundoff=x.astype(np.float64)-w.sum(axis=-2)
    recon=np.max(np.abs(roundoff))
    w=np.concatenate([w,roundoff[...,None,:]],axis=-2)
    ing,ing_error,inzeros=frozen_gain(x,d['input_norm10'],eps)
    split_check={}
    if split:
        base=WRITES.index(f"L{split['layer']}_attention")
        xh=d['split_pre_o'].reshape(*d['split_pre_o'].shape[:-1],cfg['num_attention_heads'],cfg['head_dim'])
        hp=np.einsum('...hd,hdf->...hf',xh.astype(np.float64),split['Wo'])
        oraw=d['split_o_raw']
        oerr=float(np.max(np.abs(hp.sum(axis=-2)-oraw)))
        g,ger,zero=frozen_gain(oraw,d[WRITES[base]],eps)
        hp*=g[...,None,:]
        werr=float(np.max(np.abs(hp.sum(axis=-2)-w[...,base,:])))
        assert oerr<2e-4,(oerr,werr)
        split_check=dict(head_projection_error=oerr,head_postnorm_write_error=werr,
                         head_postnorm_shared_gamma_error=ger,head_postnorm_exact_zero_positions=zero)
        # Keep the original decomposition, append head terms as a separate partition of one block.
        w=np.concatenate([w,hp],axis=-2)
    norm=w*ing[...,None,:]
    nmain=len(COMPONENTS)
    qp=d['q_proj'][idx,cue,HEAD*h:(HEAD+1)*h]
    kp=d['k_proj'][idx[:,None],nd,kvhead*h:(kvhead+1)*h]
    qc=norm[:,-1]@qW
    kc=norm[:,:-1]@kW
    qprojerr=float(np.max(np.abs(qc[:,:nmain].sum(axis=-2)-qp)))
    kprojerr=float(np.max(np.abs(kc[:,:,:nmain].sum(axis=-2)-kp)))
    assert max(qprojerr,kprojerr)<2e-4,(qprojerr,kprojerr)
    qnorm=norm_select(d['q_norm'],cue,HEAD,cfg['num_attention_heads'],seq)
    knorm=norm_select(d['k_norm'],nd,kvhead,cfg['num_key_value_heads'],seq)
    qg,qg_error,qzeros=frozen_gain(qp,qnorm,eps)
    kg,kg_error,kzeros=frozen_gain(kp,knorm,eps)
    qc*=qg[...,None,:];kc*=kg[...,None,:]
    if 'rope_cos' in d:
        base=cfg.get('rope_local_base_freq',10000)
        inter=False
        cq=norm_select(d['rope_cos'],cue,0,1,seq).astype(np.float64);sq=norm_select(d['rope_sin'],cue,0,1,seq).astype(np.float64)
        ck=norm_select(d['rope_cos'],nd,0,1,seq).astype(np.float64);sk=norm_select(d['rope_sin'],nd,0,1,seq).astype(np.float64)
        qrot=rotate(qnorm,cq,sq,inter); krot=rotate(knorm,ck,sk,inter)
        qs,qe=scaled_fit(qrot,d['actual_q']);ks,ke=scaled_fit(krot,d['actual_k'])
        assert max(qe,ke)<2e-6,(qe,ke,cq.shape,ck.shape)
    else:
        variants=[variant] if variant else [(base,inter) for base in dict.fromkeys((cfg.get('rope_local_base_freq',10000),cfg.get('rope_theta',1000000))) for inter in (False,True)]
        fitted=[]
        for base,inter in variants:
            cq,sq=rope(cue,h,base,inter);ck,sk=rope(nd,h,base,inter)
            qrot=rotate(qnorm,cq,sq,inter);krot=rotate(knorm,ck,sk,inter)
            qs,qe=scaled_fit(qrot,d['actual_q']);ks,ke=scaled_fit(krot,d['actual_k'])
            fitted.append((max(qe,ke),base,inter,cq,sq,ck,sk,qs,ks,qe,ke))
        err,base,inter,cq,sq,ck,sk,qs,ks,qe,ke=min(fitted,key=lambda a:a[0])
        assert err<2e-5,[(r[0],r[1],r[2],r[-2:]) for r in fitted]
    # Scale is global projection convention; fitted scale only identifies it, not a local extra degree of freedom.
    qscale=float(np.median(qs)); kscale=float(np.median(ks))
    assert np.max(np.abs(qs-.25))<1e-5 and np.max(np.abs(ks-.25))<1e-5
    qscale=kscale=.25
    qc=rotate(qc,cq[:,None],sq[:,None],inter)*qscale
    kc=rotate(kc,ck[...,None,:],sk[...,None,:],inter)*kscale
    qerr=float(np.max(np.abs(qc[:,:nmain].sum(axis=-2)-d['actual_q'])))
    kerr=float(np.max(np.abs(kc[:,:,:nmain].sum(axis=-2)-d['actual_k'])))
    qscore=np.einsum('bcd,bkd->bkc',qc,d['actual_k'])
    kscore=np.einsum('bd,bkcd->bkc',d['actual_q'],kc)
    actual=d['actual_score']
    qserr=float(np.max(np.abs(qscore[...,:nmain].sum(-1)-actual)))
    kserr=float(np.max(np.abs(kscore[...,:nmain].sum(-1)-actual)))
    assert max(qerr,kerr,qserr,kserr)<2e-4,(qerr,kerr,qserr,kserr)
    audit=dict(max_raw_float32_residual_roundoff=float(recon),serial_residual_replay_error=replay,qproj_error=qprojerr,kproj_error=kprojerr,
               input_gain_shared_gamma_error=ing_error,q_gain_shared_gamma_error=qg_error,k_gain_shared_gamma_error=kg_error,
               exact_zero_positions_input=inzeros,exact_zero_positions_q=qzeros,exact_zero_positions_k=kzeros,
               q_rotated_onnx_error=qe,k_rotated_onnx_error=ke,q_vector_error=qerr,k_vector_error=kerr,
               q_score_error=qserr,k_score_error=kserr,q_score_operand_scale=qscale,k_score_operand_scale=kscale,
               rope_base=base,rope_interleaved=inter,rope_tables='observed ONNX' if 'rope_cos' in d else 'analytical sanity test')
    if split:
        j=WRITES.index(f"L{split['layer']}_attention")
        for label,scores in [('Q',qscore),('K',kscore)]:
            xerr=float(np.max(np.abs(scores[...,nmain:].sum(-1)-scores[...,j])))
            assert xerr<2e-5,(label,xerr)
            split_check[f'{label}_head_partition_score_error']=xerr
        audit.update(split_check)
    return qc,kc,qscore,kscore,audit,(base,inter)


def writecsv(file,rows):
    with file.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def reduce_names(x):
    return x.reshape(len(x),2,x.shape[1]//2,*x.shape[2:]).mean(axis=2)


def summarize(rows,views):
    groups=[]
    for l in ('en','bg'):
        for c in ('A','C'):
            ix=[i for i,r in enumerate(rows) if r['lang']==l and r['condition']==c]
            for label,a in views.items():
                scores=a[ix]
                owner=scores[:,0]; rival=scores[:,1]
                margin=owner-rival
                for j,component in enumerate(COMPONENTS):
                    groups.append(dict(lang=l,condition=c,view=label,component=component,n_notes=len(ix),
                                       rival_causally_visible=(c=='C'),
                                       mean_owner_score=float(owner[:,j].mean()),mean_raw_rival_score=float(rival[:,j].mean()),
                                       mean_owner_minus_rival=float(margin[:,j].mean()) if c=='C' else None,
                                       mean_absolute_margin=float(np.abs(margin[:,j]).mean()) if c=='C' else None,
                                       raw_masked_rival_diagnostic_mean_gap=float(margin[:,j].mean()) if c=='A' else None))
    return groups


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--inputs',type=Path,default=Path('binding-shortcuts/data/inputs.json'))
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('results'))
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--batch',type=int,default=12)
    p.add_argument('--split-heads',type=int,choices=range(END))
    p.add_argument('--wait-for',type=Path,default=Path('binding-readwrite/STAGE3_DONE'))
    p.add_argument('--validate-data',action='store_true')
    a=p.parse_args()
    rows=sorted((r for r in json.loads(a.inputs.read_text()) if r['condition'] in ('A','C') and r['query']==0),
                key=lambda r:(r['lang'],r['condition'],r['note_id']))
    assert len(rows)==len({r['note_id'] for r in rows})==128
    index={r['id']:i for i,r in enumerate(rows)}
    nk=np.asarray([index[r['key_peer']] for r in rows])
    for i,r in enumerate(rows):
        p0,p1=r['source_token_positions'][:2]
        assert len(p0)==len(p1)==(1 if r['lang']=='en' else 3)
        f=r['key_positions'][0]
        assert max(p0)<f and ((max(p1)<f) if r['condition']=='C' else (min(p1)>f))
        assert rows[nk[i]]['key_positions']==r['key_positions'] and rows[nk[i]]['drug']==r['drug']
        assert rows[nk[i]]['source_token_positions']==r['source_token_positions']
        assert len(rows[nk[i]]['ids'])==len(r['ids'])
    if a.validate_data:
        print(len(rows),'verified A/C notes and exact note-name-swap donors')
        return
    if not a.wait_for.is_file():
        p.error(f'stage marker absent: {a.wait_for}')
    if a.split_heads is not None and a.out==Path(__file__).with_name('results'):
        p.error('Choose separate --out when splitting heads to protect primary results.')
    a.out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((a.assets/'config.json').read_text())
    opt=ort.SessionOptions();opt.intra_op_num_threads=a.threads;opt.enable_cpu_mem_arena=False;opt.enable_mem_pattern=False
    qcomp=[];kcomp=[];qs=[];ks=[];actual_q=[];actual_k=[];scores=[]; aud=[]; variant=None
    subword_scores=[]
    with tempfile.TemporaryDirectory(prefix='gemma-sources-') as tmp:
        graph=Path(tmp)/'sources.onnx'
        print('building truncated L10 QK graph',flush=True)
        qW,kW,hook,split=make_graph(a.assets/'model.onnx',graph,cfg,a.split_heads)
        gc.collect()
        print('loading model',flush=True)
        sess=ort.InferenceSession(str(graph),sess_options=opt,providers=['CPUExecutionProvider'])
        graph.unlink()
        fields=[o.name for o in sess.get_outputs()]
        count=0
        for lang in ('bg','en'):
            rr=[r for r in rows if r['lang']==lang]
            for j in range(0,len(rr),a.batch):
                batch=rr[j:j+a.batch]
                inp,spots=feed(sess,cfg,batch)
                values=dict(zip(fields,sess.run(fields,inp)))
                c,k,q,z,v,variant=decompose(values,spots,inp['input_ids'].shape[1],qW,kW,cfg,variant,split)
                for x,y in [(qcomp,c),(kcomp,reduce_names(k)),(qs,reduce_names(q)),(ks,reduce_names(z)),
                            (actual_q,values['actual_q']),(actual_k,reduce_names(values['actual_k'])),(scores,reduce_names(values['actual_score']))]:
                    x.append(y)
                for raw in values['actual_score']:
                    subword_scores.append(raw.reshape(2,-1).tolist())
                aud.append(v)
                count+=len(batch)
                print('reconstructed',count,'/',len(rows),flush=True)
        del sess
    qc,kc,qscore,kscore,actual_q,actual_k,actual=[np.concatenate(x,axis=0) for x in (qcomp,kcomp,qs,ks,actual_q,actual_k,scores)]
    if split:
        n=len(COMPONENTS)
        j=WRITES.index(f"L{split['layer']}_attention")
        hh=[]
        for i,r in enumerate(rows):
            for view,arr in [('Q',qscore),('K',kscore)]:
                for h in range(cfg['num_attention_heads']):
                    u,v=arr[i,:,n+h]
                    hh.append(dict(id=r['id'],lang=r['lang'],condition=r['condition'],view=view,head=h,
                                   owner_score=float(u),rival_raw_score=float(v),margin=float(u-v) if r['condition']=='C' else None,
                                   previous_layer_owner_score_replay=float(arr[i,0,j]),previous_layer_rival_raw_score_replay=float(arr[i,1,j])))
        writecsv(a.out/'per_head.csv',hh)
        gg=[]
        for l in ('en','bg'):
            for c in ('A','C'):
                for v in ('Q','K'):
                    for h in range(cfg['num_attention_heads']):
                        rr=[r for r in hh if (r['lang'],r['condition'],r['view'],r['head'])==(l,c,v,h)]
                        gg.append(dict(lang=l,condition=c,view=v,head=h,n_notes=len(rr),
                                       mean_owner_score=float(np.mean([r['owner_score'] for r in rr])),
                                       mean_rival_raw_score=float(np.mean([r['rival_raw_score'] for r in rr])),
                                       mean_owner_minus_rival=float(np.mean([r['margin'] for r in rr])) if c=='C' else None))
        writecsv(a.out/'summary.csv',gg)
        (a.out/'summary.json').write_text(json.dumps(dict(layer=split['layer'],layout=split['layout'],
            n_notes=len(rows),batch_audits=aud,groups=gg),ensure_ascii=False,indent=2)+'\n')
        return
    kdelta=np.einsum('bd,bkcd->bkc',actual_q,kc[nk]-kc)
    qdelta=np.einsum('bcd,bkd->bkc',qc[nk]-qc,actual_k)
    refk=np.einsum('bd,bkd->bk',actual_q,actual_k[nk]-actual_k)
    refq=np.einsum('bd,bkd->bk',actual_q[nk]-actual_q,actual_k)
    dkerr=float(np.max(np.abs(kdelta.sum(-1)-refk)))
    dqerr=float(np.max(np.abs(qdelta.sum(-1)-refq)))
    assert max(dqerr,dkerr)<2e-4
    views={'K_factual_fixed_Q':kscore,'Q_factual_fixed_K':qscore,'K_name_swap_delta_fixed_recipient_Q':kdelta,'Q_name_swap_delta_fixed_recipient_K':qdelta}
    groups=summarize(rows,views)
    per=[]; examples=[]
    for i,r in enumerate(rows):
        visible=r['condition']=='C'
        owner0=r['mentions'][0]['drug']; rival0=r['mentions'][1]['drug']
        examples.append(dict(id=r['id'],lang=r['lang'],condition=r['condition'],note=r['note'],
                             focal_digit=r['amounts'][0],owner=owner0,rival=rival0,
                             rival_causally_visible=visible,
                             subword_scores=subword_scores[i],mean_name_scores=actual[i].tolist(),
                             observed_owner_minus_rival=float(actual[i,0]-actual[i,1]) if visible else None,
                             K_only_name_swap_margin_delta=float(refk[i,0]-refk[i,1]) if visible else None,
                             Q_only_name_swap_margin_delta=float(refq[i,0]-refq[i,1]) if visible else None))
        for v,a0 in views.items():
            for j,c in enumerate(COMPONENTS):
                d0,d1=a0[i,:,j]
                per.append(dict(id=r['id'],lang=r['lang'],condition=r['condition'],view=v,component=c,
                                owner_score=float(d0),rival_raw_score=float(d1),rival_causally_visible=visible,
                                owner_minus_rival=float(d0-d1) if visible else None))
    writecsv(a.out/'summary.csv',groups)
    writecsv(a.out/'per_prompt.csv',per)
    (a.out/'summary.json').write_text(json.dumps(dict(n_notes=len(rows),layers_zero_based=list(range(END)),head=HEAD,
        query='first note digit',keys='owner and rival name subwords, mean raw QK per name; no softmax aggregation',
        components=COMPONENTS,hook_audit=hook,batch_audits=aud,
        swap_reconstruction_abs_max={'K_fixed_Q':dkerr,'Q_fixed_K':dqerr},
        interpretation='Each factual view decomposes the same raw pre-softmax QK score while holding the opposite operand fixed. Do not add them. The name-swap views are separate exact one-sided algebraic contrasts, not end-to-end reruns. This is additive frozen-scale attribution, not an intervention that removes a write before later layers recompute. In A the rival is causally masked and its dot product is only a raw diagnostic.',
        groups=groups, examples=examples),ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':main()
