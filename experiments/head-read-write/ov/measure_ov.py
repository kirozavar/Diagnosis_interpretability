"""Measure L10H3 token writes and their effect on the L11H2 digit key."""
import argparse,csv,gc,json
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto as TP,helper as H,numpy_helper as NH
import onnxruntime as ort

def graph(src,dst,cfg):
    m=onnx.load(str(src),load_external_data=False);g=m.graph;nodes={n.name:n for n in g.node}
    att=lambda l,n:nodes[f'/model/layers.{l}/self_attn/{n}']
    Hn,D,C=cfg['num_attention_heads'],cfg['head_dim'],cfg['hidden_size']
    p10=att(10,'Softmax').output[0]; v10=att(10,'MatMul_1').input[1]
    k10=att(10,'MatMul').input[1]
    out10=att(10,'o_proj/MatMul')
    raw=out10.input[0];full=out10.output[0]
    W=NH.to_array(next(w for w in g.initializer if w.name==out10.input[1])).copy()
    assert W.shape==(Hn*D,C)
    use=f'probe_h3_write'
    idx=next(i for i,n in enumerate(g.node) if n.name==out10.name)
    out10.input[0]=use
    g.node.insert(idx,H.make_node('Where',['replace_head','write_values',raw],[use]))
    l11=att(11,'MatMul');q,k=l11.input; score=l11.output[0]
    while g.node[-1].output[0]!=score:g.node.pop()
    def info(n,t,s):return H.make_tensor_value_info(n,t,s)
    g.input.extend([info('replace_head',TP.BOOL,['B','T',Hn*D]),info('write_values',TP.FLOAT,['B',1,Hn*D])])
    del g.output[:]
    for n,sh in [(p10,['B',Hn,'T','T']),(v10,['B',Hn,'T',D]),(k10,['B',Hn,D,'T']),(raw,['B','T',Hn*D]),
                 (use,['B','T',Hn*D]),(full,['B','T',C]),(q,['B',Hn,'T',D]),(k,['B',Hn,D,'T']),(score,['B',Hn,'T','T'])]:
        g.output.append(info(n,TP.FLOAT,sh))
    used={x for n in g.node for x in n.input}
    for l in reversed(range(len(g.initializer))):
        if g.initializer[l].name not in used:del g.initializer[l]
    for l in reversed(range(len(g.input))):
        if g.input[l].name not in used:del g.input[l]
    onnx.save(m,str(dst))
    return dict(p10=p10,v10=v10,k10=k10,raw=raw,use=use,full=full,q=q,k=k,score=score),W

class Runner:
    def __init__(self,sess,cfg,taps,inputs):
        self.s,self.t=sess,taps
        self.H=cfg['num_attention_heads'];self.D=cfg['head_dim']; self.B=len(inputs);self.L=max(len(r['ids']) for r in inputs)
        self.i=np.arange(self.B);self.e=np.array([len(r['ids'])-1 for r in inputs])
        self.keys=np.array([r['key_positions'] for r in inputs]);self.f=self.keys[:,0]
        ids=np.full((self.B,self.L),cfg['pad_token_id'],np.int64); mask=np.zeros_like(ids);pos=np.zeros_like(ids)
        for j,r in enumerate(inputs):
            n=len(r['ids']);ids[j,:n]=r['ids'];mask[j,:n]=1;pos[j,:n]=np.arange(n)
        d=dict(input_ids=ids,attention_mask=mask,position_ids=pos)
        self.names={x.name for x in sess.get_inputs()}
        for name in self.names:
            if name.startswith('past_key_values.'):d[name]=np.zeros((self.B,cfg['num_key_value_heads'],0,self.D),np.float32)
        self.base={k:v for k,v in d.items() if k in self.names}
    def run(self,write=None,capture=False):
        f=np.zeros((self.B,self.L,self.H*self.D),bool);v=np.zeros((self.B,1,self.H*self.D),np.float32)
        q=slice(3*self.D,4*self.D)
        if write is not None:
            f[self.i,self.f,q]=True;v[:,0,q]=write
        feed={**self.base,'replace_head':f,'write_values':v}
        labels=list(self.t) if capture else ['k','raw','use']
        raw=self.s.run([self.t[k] for k in labels],feed)
        z=dict(zip(labels,raw))
        np.testing.assert_array_equal(z['use'],np.where(f,v,z['raw']))
        k=z['k'].transpose(0,1,3,2)
        return k[self.i[:,None],2,self.keys],z

def clear(rows,base_results,errors):
    vals={}
    for mode,c in base_results.items():
        vals[mode]=np.einsum('bd,bkd->bk',errors['Q'],c)
    baseline=vals['clean']
    shift={m:z-vals['remove_names'] for m,z in vals.items()}
    for j,r in enumerate(rows):
        r.update({f'score_{k}_first':float(x[j,0]) for k,x in vals.items()})
        r.update({f'score_{k}_second':float(x[j,1]) for k,x in vals.items()})
        r.update({f'delta_{k}_first':float(x[j,0]) for k,x in shift.items()})
        r['two_span_additive_first_error']=float(shift['clean'][j,0]-shift['remove_owner'][j,0]-shift['remove_rival'][j,0])
        r['norm_only_rival_removal_delta']=float(vals['remove_rival'][j,0]-baseline[j,0])
    return rows

def study(run,records,W,audit):
    i=run.i; f=run.f;ans=run.e;D=run.D
    wo=W[3*D:4*D]
    keys,z=run.run(capture=True)
    p=z['p10'][i,3,f];v=z['v10'][i,3]
    for h in range(1,run.H):
        assert np.array_equal(z['v10'][:,0],z['v10'][:,h])
        assert np.array_equal(z['k10'][:,0],z['k10'][:,h])
    raw=z['raw'][i,f];head=raw[:,3*D:4*D]
    rec=(p[...,None]*v).sum(1)
    audit['weighted_head_abs_error']=max(audit['weighted_head_abs_error'],float(np.max(np.abs(head-rec))))
    np.testing.assert_allclose(head,rec,atol=2e-5,rtol=1e-5)
    wo_replay=raw@W
    audit['output_proj_max_abs_error']=max(audit['output_proj_max_abs_error'],float(np.max(np.abs(wo_replay-z['full'][i,f]))))
    np.testing.assert_allclose(wo_replay,z['full'][i,f],atol=1e-4,rtol=1e-5)
    Q=z['q'][i,2,ans].copy()
    ref=z['score'][i[:,None],2,ans[:,None],run.keys]
    err=float(np.max(np.abs(np.einsum('bd,bkd->bk',Q,keys)-ref)))
    audit['L11_QK_max_abs_error']=max(audit['L11_QK_max_abs_error'],err);assert err<2e-5
    own,riv,om,rm,ovec,rvec,rawrows=[],[],[],[],[],[],[]
    for j,r in enumerate(records):
        sp=r['source_token_positions']; assert len(sp)==2
        # Both name spans are the semantic owners of first and second durations.
        a,b=sp
        aa,bb=p[j,a],p[j,b]
        w1=float(aa.sum());w2=float(bb.sum())
        a1=aa@v[j,a];b1=bb@v[j,b]
        d1=a1/w1 if w1>0 else v[j,a].mean(0)
        d2=b1/w2 if w2>0 else v[j,b].mean(0)
        u1,u2=d1@wo,d2@wo
        cosine=float(u1@u2/(np.linalg.norm(u1)*np.linalg.norm(u2)))
        assert w1>0
        if r['condition']=='A':assert w2==0.
        else:assert w2>0
        own.append(a1);riv.append(b1);om.append(w1);rm.append(w2);ovec.append(d1);rvec.append(d2)
        rawrows.append(dict(id=r['id'],key_peer=r['key_peer'],note_id=r['note_id'],lang=r['lang'],condition=r['condition'],frame=r['template'],
            target_slot=r['target_slot'],query=r['drug'],owner=r['mentions'][0]['drug'],rival=r['mentions'][1]['drug'],
            owner_mass=w1,rival_mass=w2,owner_write_norm=float(np.linalg.norm(u1)),rival_write_norm=float(np.linalg.norm(u2)),ov_write_cos=cosine,
            whole_head_output_norm=float(np.linalg.norm(head[j]@wo)),
            name_only_output_norm_ratio=float(np.linalg.norm((a1+b1)@wo)/np.linalg.norm(head[j]@wo))))
    own=np.array(own);riv=np.array(riv);ovec=np.array(ovec);rvec=np.array(rvec)
    other=rec-own-riv
    # Matched 10%-attention-equivalent source write at the focal digit. No reallocation
    # to competing positions: this is an intervention on the weighted-value sum.
    modes=dict(remove_names=other,remove_owner=other+riv,remove_rival=other+own,
          replay_decomposition=own+riv+other,only_names_no_other=own+riv,
          insert_owner_at_10pct=other+np.float32(.1)*ovec,insert_rival_at_10pct=other+np.float32(.1)*rvec)
    ret={'clean':keys}
    for mode,value in modes.items():
        k,x=run.run(value.astype(np.float32));ret[mode]=k
        e=float(np.max(np.abs(k[:,1]-keys[:,1])))
        audit['non_focal_key_max_error']=max(audit['non_focal_key_max_error'],e);assert e<2e-6
        if mode=='replay_decomposition':
            err=float(np.max(np.abs(k-keys)))
            audit['recomputed_full_write_key_abs_error']=max(audit['recomputed_full_write_key_abs_error'],err);assert err<1e-4
    return clear(rawrows,ret,{'Q':Q}),Q,ret

def aggregate(rows,keys,q,audit):
    by={r['id']:i for i,r in enumerate(rows)}
    for j,r in enumerate(rows):
        k=by[r['key_peer']];s=2*r['target_slot']-1
        for mode,arr in keys.items():
            ds=(arr[k]-arr[j])@q[j]
            r['key_swap_first_'+mode]=float(s*ds[0])
            r['key_swap_both_'+mode]=float(s*(ds[0]-ds[1]))
    a={}
    for lang in ('en','bg'):
      a[lang]={}
      for c in ('A','C'):
        z=[r for r in rows if r['lang']==lang and r['condition']==c];f=[r for r in z if r['target_slot']==0]
        assert len(z)==64 and len(f)==32
        mean=lambda l,key:float(np.mean([r[key] for r in l]))
        a[lang][c]=dict(n_notes=len(f),mean_owner_mass=mean(f,'owner_mass'),mean_rival_mass=mean(f,'rival_mass'),ov_cos=mean(f,'ov_write_cos'),
            median_ov_cos=float(np.median([r['ov_write_cos'] for r in f])),mean_name_only_norm_ratio=mean(f,'name_only_output_norm_ratio'),
            # fixed clean query; both recipient and name-swapped donor receive same intervention.
            first_key_swap={k:mean(z,'key_swap_first_'+k) for k in keys},
            both_key_swap={k:mean(z,'key_swap_both_'+k) for k in keys},
            role_matrix_10pct_fixed_query=[
                [mean([r for r in z if r['target_slot']==col],f'delta_insert_{role}_at_10pct_first') for col in (0,1)]
                for role in ('owner','rival')],
            local_first_score_additivity_abs_mean=float(np.mean([abs(r['two_span_additive_first_error']) for r in z])))
        rr=a[lang][c]['role_matrix_10pct_fixed_query']
        a[lang][c]['role_matrix_mean_same_minus_other']=((rr[0][0]-rr[0][1])+(rr[1][1]-rr[1][0]))/2
        k=a[lang][c]['first_key_swap'];base=k['remove_names']
        a[lang][c]['fixed_query_first_key_additive_prediction']=k['remove_owner']+k['remove_rival']-base
        a[lang][c]['fixed_query_first_key_additive_mean_residual']=k['clean']-(k['remove_owner']+k['remove_rival']-base)
    return dict(conditions=a,audit=audit,matrix_definition='Rows written owner/rival; columns clean query for owner/rival; score change at first key. Baseline subtracts both name writes; other attention-weighted values stay fixed. All interventions recompute the full L10 block tail and L11 key pipeline.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('assets','inputs','out','wait_for'):p.add_argument('--'+n.replace('_','-'),type=Path,required=n!='wait_for')
    p.add_argument('--batch',type=int,default=20);p.add_argument('--threads',type=int,default=6)
    a=p.parse_args()
    if a.wait_for and not a.wait_for.is_file():p.error('Finish QK first')
    cfg=json.loads((a.assets/'config.json').read_text())
    assert cfg['num_key_value_heads']==1 and cfg['num_attention_heads']==4
    R=[r for r in json.loads(a.inputs.read_text()) if r['condition'] in ('A','C')]
    a.out.mkdir(parents=True,exist_ok=True)
    audit=dict(weighted_head_abs_error=0,output_proj_max_abs_error=0,L11_QK_max_abs_error=0,
               non_focal_key_max_error=0,recomputed_full_write_key_abs_error=0,num_KV_heads=cfg['num_key_value_heads'])
    graph_path=a.out/'temporary.onnx'
    opts=ort.SessionOptions();opts.intra_op_num_threads=a.threads;opts.enable_cpu_mem_arena=False;opts.enable_mem_pattern=False
    try:
        taps,W=graph(a.assets/'model.onnx',graph_path,cfg);gc.collect()
        s=ort.InferenceSession(str(graph_path),sess_options=opts,providers=['CPUExecutionProvider']);graph_path.unlink()
        all_rows=[];coords={};qs=[]
        for start in range(0,len(R),a.batch):
            rr=R[start:start+a.batch];rows,Q,ret=study(Runner(s,cfg,taps,rr),rr,W,audit)
            all_rows.extend(rows);qs.append(Q)
            for k,v in ret.items():coords.setdefault(k,[]).append(v)
            print('OV batch',start+len(rr),'/',len(R),flush=True)
        s=aggregate(all_rows,{k:np.concatenate(v) for k,v in coords.items()},np.concatenate(qs),audit)
        (a.out/'summary.json').write_text(json.dumps(s,indent=2))
        with (a.out/'per_prompt.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=all_rows[0]);w.writeheader();w.writerows(all_rows)
        print(json.dumps(s),flush=True)
    finally:graph_path.unlink(missing_ok=True)
if __name__=='__main__':main()
