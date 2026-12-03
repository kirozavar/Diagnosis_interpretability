"""Exact query × L10H3 name-write effects on L11H2 and Gemma's answer margin."""
import argparse,csv,gc,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as H,numpy_helper as NH,TensorProto as TP
import onnxruntime as ort

def graph(src,dst,digit_ids):
    m=onnx.load(src); g=m.graph
    a=lambda l,k: next(n for n in g.node if n.name==f'/model/layers.{l}/self_attn/{k}')
    v=lambda n,t,s: H.make_tensor_value_info(n,t,s)
    def insert(n,x):g.node.insert(next(i for i,t in enumerate(g.node) if n.name==t.name),x)
    ov=a(10,'MatMul_1')
    s=ov.input[0];ov.input[0]='edited_l10_prob'
    g.initializer.append(NH.from_array(np.zeros((),np.float32),'zero_prob'))
    insert(ov,H.make_node('Where',['cut_l10_prob','zero_prob',s],[ov.input[0]]))
    n=a(11,'MatMul')
    old_q,old_k=n.input
    for i,typ in enumerate(['q','k']):
        old=n.input[i];n.input[i]='used_'+typ
        insert(n,H.make_node('Where',['swap_'+typ,'donor_'+typ,old],[n.input[i]]))
    B,T,C,D='B','T',640,256
    for n,t,sh in [('cut_l10_prob',TP.BOOL,[B,4,T,T]),('swap_q',TP.BOOL,[B,4,T,1]),('donor_q',TP.FLOAT,[B,1,1,D]),('swap_k',TP.BOOL,[B,4,1,T]),('donor_k',TP.FLOAT,[B,1,D,T]),('end_idx',TP.INT64,[B,2])]:
        g.input.append(v(n,t,sh))
    lm=g.node[-1];assert lm.name=='/lm_head/MatMul'
    W=NH.to_array(next(x for x in g.initializer if x.name==lm.input[1]))
    g.initializer.append(NH.from_array(W[:,digit_ids].copy(),'digit_unemb'))
    hidden=lm.input[0];del g.node[-1]
    g.node.extend([H.make_node('GatherND',[hidden,'end_idx'],['end_hidden']),H.make_node('MatMul',['end_hidden','digit_unemb'],['digit_logits'])])
    del g.output[:]
    for n,sh in [('digit_logits',[B,len(digit_ids)]),(old_q,[B,4,T,D]),(old_k,[B,4,D,T]),('used_q',[B,4,T,D]),('used_k',[B,4,D,T]),(a(11,'Softmax').output[0],[B,4,T,T])]:
        g.output.append(v(n,TP.FLOAT,sh))
    onnx.save(m,dst)
    return old_q,old_k,a(11,'Softmax').output[0]
def write(dst,rows):
    with open(dst,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def nonsynthetic_batches(x,k=24):
    records=defaultdict(list)
    for r in x:
        if r['condition'] in ('A','C'):records[r['note_id']].append(r)
    rr=[]
    for n,z in sorted(records.items()):
        z.sort(key=lambda i:i['target_slot'])
        assert len(z)==2
        a,b=z
        assert len(a['ids'])==len(b['ids'])
        assert a['key_positions']==b['key_positions'] and a['digit_ids']==b['digit_ids']
        assert all(i in a['query_positions'] for i,(p,q) in enumerate(zip(a['ids'],b['ids'])) if p!=q)
        rr.extend(z)
    for i in range(0,len(rr),k):
        yield rr[i:i+k]

def experiment(s,b,digit_map,names):
    q,k,p=names
    B,T=len(b),max(len(r['ids']) for r in b); i=np.arange(B); peer=i^1
    lengths=np.array([len(r['ids']) for r in b]); endpoint=lengths-1
    keys=np.array([r['key_positions'] for r in b])
    idx=np.zeros((B,T),np.int64); mask=np.zeros_like(idx)
    for j,r in enumerate(b):
        idx[j,:lengths[j]]=r['ids'];mask[j,:lengths[j]]=1
    f=dict(input_ids=idx,attention_mask=mask,end_idx=np.stack([i,endpoint],-1),
           cut_l10_prob=np.zeros((B,4,T,T),bool),swap_q=np.zeros((B,4,T,1),bool),donor_q=np.zeros((B,1,1,256),np.float32),swap_k=np.zeros((B,4,1,T),bool),donor_k=np.zeros((B,1,256,T),np.float32))
    for node in s.get_inputs():
        if node.name.startswith('past_key_values.'):f[node.name]=np.zeros((B,1,0,256),np.float32)
    def run(outputs):
        return dict(zip(outputs,s.run(outputs,f)))
    z=run(['digit_logits',q,k,p])
    def get(x,slot):
        if x.ndim==4:return x[i,2,endpoint,keys[:,slot]]
    headslice=lambda x:x[i,2,endpoint].reshape(B,1,1,256)
    def metrics(x):
        di=np.array([[digit_map[v] for v in r['digit_ids']] for r in b])
        logits=x['digit_logits']
        rank=np.log(np.maximum(get(x[p],0),1e-40))-np.log(np.maximum(get(x[p],1),1e-40))
        return np.stack((logits[i,di[:,0]]-logits[i,di[:,1]],rank),-1)
    Q0=headslice(z[q]);K0=z[k][:,2]
    for r,j in zip(b,i):
        for slot in (0,1):
            # Remove the true name's OV write, without attention renormalization.
            t=r['key_positions'][slot]
            f['cut_l10_prob'][j,3,t,[m for m in r['source_token_positions'][slot] if m<t]]=True
    deleted=run(['digit_logits',q,k,p])
    K1=deleted[k][:,2]
    key_sel=np.broadcast_to(keys[:,None,:],(B,256,2))
    clean_digit_k=np.take_along_axis(K0,key_sel,axis=2)
    cut_digit_k=np.take_along_axis(K1,key_sel,axis=2)
    np.testing.assert_array_equal(clean_digit_k,clean_digit_k[peer])
    np.testing.assert_array_equal(cut_digit_k,cut_digit_k[peer])
    f['cut_l10_prob'][:]=False
    f['swap_k'][i[:,None],2,0,keys]=True
    f['donor_k'][:,0]=K0
    f['swap_q'][i,2,endpoint,0]=True
    f['donor_q'][:]=Q0
    same=run(['digit_logits','used_q','used_k',p])
    np.testing.assert_array_equal(same['digit_logits'],z['digit_logits'])
    out={'clean':metrics(z),'delete_l10h3_owner_write':metrics(deleted)}
    for q_alt in (False,True):
        f['donor_q'][:]=Q0[peer] if q_alt else Q0
        for k_alt in (False,True):
            f['donor_k'][:,0]=K1 if k_alt else K0
            x=run(['digit_logits','used_q','used_k',p])
            np.testing.assert_array_equal(x['used_q'][i,2,endpoint],f['donor_q'][:,0,0])
            expect_k=z[k].copy()
            np.put_along_axis(expect_k[:,2],key_sel,cut_digit_k if k_alt else clean_digit_k,axis=2)
            np.testing.assert_array_equal(x['used_k'],expect_k)
            out[f'exact_q{int(q_alt)}k{int(k_alt)}']=metrics(x)
    return [dict(id=r['id'],note_id=r['note_id'],lang=r['lang'],condition=r['condition'],frame=r['template'],target_slot=r['target_slot'],
                 **{f'{name}_{metric}':float(vals[j,u]) for name,vals in out.items() for u,metric in enumerate(['margin','rank'])}) for j,r in enumerate(b)]

def stats(rr):
    s={}
    for lang in ('en','bg'):
        for c in ('A','C'):
            x=defaultdict(list)
            for r in rr:
                if r['lang']==lang and r['condition']==c:x[r['note_id']].append(r)
            summary={'n_notes':len(x)}
            for end in ('margin','rank'):
                def yy(a,b,name):return a[name+'_'+end]-b[name+'_'+end]
                def query_unit(a,b,key):return ((a[f'exact_q0k{key}_{end}']-a[f'exact_q1k{key}_{end}'])+(b[f'exact_q1k{key}_{end}']-b[f'exact_q0k{key}_{end}']))/2
                d=[dict(clean_total=yy(a,b,'clean'),whole_write_removed_total=yy(a,b,'delete_l10h3_owner_write'),
                        q_sensitive_clean_keys=query_unit(a,b,0),q_sensitive_cut_keys=query_unit(a,b,1),
                        interaction=query_unit(a,b,0)-query_unit(a,b,1)) for a,b in x.values()]
                summary[end]={k:float(np.mean([r[k] for r in d])) for k in d[0]}
                if end=='margin':
                    summary['margin_both_wins']={k:sum(a[k+'_margin']>0 and b[k+'_margin']<0 for a,b in x.values()) for k in ('clean','delete_l10h3_owner_write','exact_q0k1')}
            s[f'{lang}_{c}']=summary
    return s
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--threads',type=int,default=4);p.add_argument('--out',type=Path,default=Path('query-discovery/comparison/results'));a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    inputs=json.load(open(a.root/'binding-shortcuts/data/inputs.json'))
    digits=sorted({v for r in inputs for v in r['digit_ids']})
    path=a.out/'work.onnx'
    try:
        taps=graph(a.root/'layer-assets/model.onnx',path,digits);gc.collect()
        opts=ort.SessionOptions();opts.intra_op_num_threads=a.threads;opts.enable_cpu_mem_arena=False;opts.enable_mem_pattern=False
        sess=ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider']);path.unlink()
        rows=[]
        for batch in nonsynthetic_batches(inputs):
            rows.extend(experiment(sess,batch,{v:j for j,v in enumerate(digits)},taps))
            print(len(rows),stats(rows) if len(rows)==256 else '',flush=True)
        write(a.out/'per_prompt.csv',rows)
        (a.out/'summary.json').write_text(json.dumps(stats(rows),indent=2))
    finally:path.unlink(missing_ok=True)
