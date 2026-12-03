"""Intervene on pre-o_proj head outputs and pre-softmax digits on fixed two-drug prompts."""
import argparse, csv, gc, json
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
import onnxruntime as ort

LAYERS=(11,12)

def build_graph(src,dst,cfg):
    m=onnx.load(str(src),load_external_data=False)
    g=m.graph
    tp=lambda name,dtype,sh:helper.make_tensor_value_info(name,dtype,sh)
    g.initializer.append(numpy_helper.from_array(np.array(-np.inf,np.float32),'neg_inf'))
    last=g.node[-1]
    assert last.name=='/lm_head/MatMul'
    g.node.insert(len(g.node)-1,helper.make_node('GatherND',[last.input[0],'last_indices'],['answer_hidden']))
    last.input[0]='answer_hidden'
    del g.output[:]
    g.input.append(tp('last_indices',TensorProto.INT64,['B',2]))
    g.output.append(tp('logits',TensorProto.FLOAT,['B',cfg['vocab_size']]))
    d=cfg['num_attention_heads']*cfg['head_dim']
    taps={}
    for l in LAYERS:
        prefix=f'/model/layers.{l}/self_attn/'
        i,sm=next((i,n) for i,n in enumerate(g.node) if n.name.startswith(prefix) and n.op_type=='Softmax')
        assert next(a.i for a in sm.attribute if a.name=='axis') in (-1,3)
        score=sm.input[0]
        sm.input[0]=f'cut_scores{l}'
        g.node.insert(i,helper.make_node('Where',[f'cut{l}','neg_inf',score],[sm.input[0]]))
        g.input.append(tp(f'cut{l}',TensorProto.BOOL,['B','H','T','T']))
        pro=sm.output[0]
        g.output.append(tp(pro,TensorProto.FLOAT,['B','H','T','T']))
        i,n=next((i,n) for i,n in enumerate(g.node) if n.name==prefix+'o_proj/MatMul')
        val=n.input[0]
        parents={o:p for p in g.node for o in p.output}
        flatten=parents[val]
        transpose=parents[flatten.input[0]]
        matmul=parents[transpose.input[0]]
        assert flatten.op_type=='Reshape' and transpose.op_type=='Transpose' and matmul.op_type=='MatMul'
        assert list(next(a.ints for a in transpose.attribute if a.name=='perm'))==[0,2,1,3]
        assert list(next(w.dims for w in g.initializer if w.name==n.input[1]))==[d,cfg['hidden_size']]
        out=f'head_out{l}'
        n.input[0]=out
        g.node.insert(i,helper.make_node('Where',[f'write{l}',f'values{l}',val],[out]))
        g.input.extend([tp(f'write{l}',TensorProto.BOOL,['B','T',d]),tp(f'values{l}',TensorProto.FLOAT,['B',1,d])])
        g.output.extend([tp(x,TensorProto.FLOAT,['B','T',d]) for x in (val,out)])
        taps[l]=(pro,val,out)
    onnx.save(m,str(dst))
    return taps

class Run:
    def __init__(self,sess,cfg,taps,inputs):
        self.sess,self.taps=sess,taps
        self.b,self.t=len(inputs),max(map(len,inputs))
        self.h,self.d=cfg['num_attention_heads'],cfg['head_dim']
        self.i=np.arange(self.b)
        self.end=np.array([len(x)-1 for x in inputs])
        shape=self.b,self.t
        seq=np.full(shape,cfg['pad_token_id'],np.int64)
        mask,pos=np.zeros(shape,np.int64),np.zeros(shape,np.int64)
        for j,x in enumerate(inputs):
            seq[j,:len(x)]=x
            mask[j,:len(x)]=1
            pos[j,:len(x)]=np.arange(len(x))
        self.base=dict(input_ids=seq,attention_mask=mask,position_ids=pos,last_indices=np.column_stack([self.i,self.end]))
        self.base={k:v for k,v in self.base.items() if k in {x.name for x in sess.get_inputs()}}
        for x in sess.get_inputs():
            if x.name.startswith('past_key_values.'):
                self.base[x.name]=np.zeros((self.b,cfg['num_key_value_heads'],0,self.d),np.float32)
    def __call__(self,blocks=(),patch=()):
        B,H,T,D=self.b,self.h,self.t,self.d
        inputs=self.base.copy()
        for l in LAYERS:
            cut=np.zeros((B,H,T,T),bool)
            write=np.zeros((B,T,H*D),bool)
            value=np.zeros((B,1,H*D),np.float32)
            for ll,h,keys in blocks:
                if ll==l:
                    for k in keys:
                        assert np.all((0<=k)&(k<=self.end))
                        cut[self.i,h,self.end,k]=True
            for ll,h,v in patch:
                if ll==l:
                    sl=slice(h*D,(h+1)*D)
                    write[self.i,self.end,sl]=True
                    value[:,0,sl]=v[:,sl]
            inputs.update({f'cut{l}':cut,f'write{l}':write,f'values{l}':value})
        reads=['logits']+[x for l in LAYERS for x in self.taps[l]]
        r=dict(zip(reads,self.sess.run(reads,inputs)))
        probs,base={},{ }
        for l,(p,u,v) in self.taps.items():
            np.testing.assert_array_equal(r[v],np.where(inputs[f'write{l}'],inputs[f'values{l}'],r[u]))
            assert not r[p][inputs[f'cut{l}']].any() and np.isfinite(r[p]).all()
            assert np.max(np.abs(r[p].sum(axis=-1)[self.i,:,self.end]-1)) < 5e-6
            probs[l]=r[p][self.i,:,self.end]
            base[l]=r[u][self.i,self.end]
        return r['logits'],probs,base

def test(runner,records):
    i=runner.i
    p=i^1
    s=np.array([r['target_slot'] for r in records])
    digits=np.asarray([r['digit_ids'] for r in records])
    keys=np.asarray([r['key_positions'] for r in records])
    a,b=digits[i,s],digits[i,1-s]
    target,other=keys[i,s],keys[i,1-s]
    assert np.all(a[p]==b)
    clean,base_prob,states=runner()
    clean_m=clean[i,a]-clean[i,b]
    selected=[(11,2),(12,1),(11,3)]
    patch=lambda heads,donor: [(l,h,states[l][donor]) for l,h in heads]
    control,*_=runner(patch=patch(selected,i))
    np.testing.assert_array_equal(control,clean)
    same,*_=runner()
    np.testing.assert_array_equal(same,clean)
    modes={'clean':((),())}
    for l,h in selected:
        label=f'L{l}H{h}'
        for name,cut in [('target',(target,)),('rival',(other,)),('both',(target,other)),('first',(keys[:,0],)),('second',(keys[:,1],)),('unit_both',(target+1,other+1))]:
            modes[f'{label}_block_{name}']=([(l,h,cut)],())
        modes[f'{label}_swap_query']=((),patch([(l,h)],p))
        modes[f'{label}_zero']=((),[(l,h,np.zeros_like(states[l]))])
    modes['dominant_pair_block_rival']=([(l,h,(other,)) for l,h in selected[:2]],())
    modes['dominant_pair_swap_query']=((),patch(selected[:2],p))
    modes['L11H2_swap_plus_L12H1_block_both']=([(12,1,(target,other))],patch([(11,2)],p))
    modes['L11H2_and_L11H3_swap_query']=((),patch([(11,2),(11,3)],p))
    per,attn=[],[]
    for name,(blocks,patches) in modes.items():
        logits=clean if name=='clean' else runner(blocks,patches)[0]
        m=logits[i,a]-logits[i,b]
        winners=logits.argmax(axis=-1)
        for j,r in enumerate(records):
            k,f=keys[j]
            per.append(dict(note_id=r['note_id'],template=r.get('template',r['note_id'].split('-')[0]),target_slot=int(s[j]),drug=r['drug'],
                target_digit=r['amounts'][s[j]],rival_digit=r['amounts'][1-s[j]],condition=name,margin=float(m[j]),delta_margin=float(m[j]-clean_m[j]),
                choice_correct=bool(m[j]>0),top_correct=bool(winners[j]==a[j]),top_rival=bool(winners[j]==b[j]),top_id=int(winners[j])))
            if name=='clean':
                for l in LAYERS:
                    for h in range(runner.h):
                        q=base_prob[l][j,h]
                        attn.append(dict(note_id=r['note_id'],target_slot=int(s[j]),layer=l,head=h,first=float(q[k]),last=float(q[f]),target=float(q[target[j]]),rival=float(q[other[j]]),target_ranks_higher=bool(q[target[j]]>q[other[j]])))
    return per,attn

def original_h3(sess,cfg,taps,prior):
    pairs=json.loads((prior/'raw_patch_results.json').read_text())['languages']['en']['rows']
    run=Run(sess,cfg,taps,[x for r in pairs for x in r['input_ids']])
    i=run.i; peer=i^1
    digit=np.array([r['digit_position'] for r in pairs for _ in range(2)])
    answer=np.array([t for r in pairs for t in r['choice_tokens']])
    clean,probs,states=run()
    margin=lambda z: z[i,answer]-z[i,answer[peer]]
    m=margin(clean)
    np.testing.assert_allclose(m,[x for r in pairs for x in r['clean_correct_minus_rival']],rtol=0,atol=1e-4)
    experiments={
        'clean':((),()),
        'blockH2':([(11,2,(digit,))],()),
        'blockH3':([(11,3,(digit,))],()),
        'blockH2_H3':([(11,2,(digit,)),(11,3,(digit,))],()),
        'blockH2_L12H1':([(11,2,(digit,)),(12,1,(digit,))],()),
        'blockH2_L12H1_H3':([(11,2,(digit,)),(12,1,(digit,)),(11,3,(digit,))],()),
        'block_all_heads_L11_L12':([(l,h,(digit,)) for l in LAYERS for h in range(run.h)],()),
        'swapH3':((),[(11,3,states[11][peer])]),
        'zeroH3':((),[(11,3,np.zeros_like(states[11]))]),
        'swapH2':((),[(11,2,states[11][peer])]),
        'swapH2_H3':((),[(11,2,states[11][peer]),(11,3,states[11][peer])]),
    }
    rows=[]
    for mode,(blocks,patches) in experiments.items():
        z=clean if mode=='clean' else run(blocks,patches)[0]
        mm=margin(z)
        for j in i:
            rows.append(dict(case_id=pairs[j//2]['case_id'],receiver_digit=pairs[j//2]['amounts'][j%2],
                condition=mode,margin=float(mm[j]),delta_from_clean=float(mm[j]-m[j]),
                L11H2_clean_digit_attention=float(probs[11][j,2,digit[j]]),
                L11H3_clean_digit_attention=float(probs[11][j,3,digit[j]]),
                L11H3_digit_rank=int(1+(probs[11][j,3]>probs[11][j,3,digit[j]]).sum())))
    return rows

def write_csv(name,rows):
    with name.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def summarize(rows,attn):
    summary={}
    groups={c:[r for r in rows if r['condition']==c] for c in dict.fromkeys(r['condition'] for r in rows)}
    clean=groups['clean']; C=lambda rs,k: {r['note_id']:sum(x[k] for x in rs if x['note_id']==r['note_id'])==2 for r in rs}
    for c,rr in groups.items():
        d=np.asarray([r['delta_margin'] for r in rr]); c0=C(clean,'top_correct'); c1=C(rr,'top_correct')
        dd={t:float(np.mean(d[[r['template']==t for r in rr]])) for t in sorted({r['template'] for r in rr})}
        rng=np.random.default_rng(42); vals=list(dd.values())
        ci=np.quantile(rng.choice(vals,size=(5000,len(vals)),replace=True).mean(1),[.025,.975])
        summary[c]=dict(top_correct=sum(r['top_correct'] for r in rr),target_vs_rival=sum(r['choice_correct'] for r in rr),both_top=sum(c1.values()),both_choice=sum(C(rr,'choice_correct').values()),
          top_rival=sum(r['top_rival'] for r in rr),top_target_to_rival=sum(a['top_correct'] and b['top_rival'] for a,b in zip(clean,rr)),
          correct_target_to_rival_pairwise=sum(a['choice_correct'] and not b['choice_correct'] for a,b in zip(clean,rr)),
          both_correct_to_both_rival=sum(all(r['top_rival'] for r in rr if r['note_id']==n) for n,v in c0.items() if v),
          notes_gained=sum(c1[n] and not c0[n] for n in c0),notes_lost=sum(c0[n] and not c1[n] for n in c0),
          mean_margin=float(np.mean([r['margin'] for r in rr])),mean_margin_shift=float(d.mean()),cluster_bootstrap_delta_ci95=ci.tolist(),
          margin_improved=int((d>0).sum()),margin_decreased=int((d<0).sum()),n=len(rr),notes=len(c0),
          by_target_slot={str(s):dict(mean_shift=float(np.mean([r['delta_margin'] for r in rr if r['target_slot']==s])),top_correct=sum(r['top_correct'] for r in rr if r['target_slot']==s)) for s in (0,1)})
    for l,h in [(11,2),(12,1),(11,3)]:
        rr=[r for r in attn if r['layer']==l and r['head']==h]
        delta=[np.log(max(p['first'],1e-40)/max(p['last'],1e-40))-np.log(max(q['first'],1e-40)/max(q['last'],1e-40)) for p,q in zip(rr[::2],rr[1::2])]
        summary[f'L{l}H{h}_attention']=dict(both_ranks_target=sum(C(rr,'target_ranks_higher').values()),target_ranks_higher=sum(r['target_ranks_higher'] for r in rr),
          earlier_ranks_higher=sum(r['first']>r['last'] for r in rr),later_ranks_higher=sum(r['last']>r['first'] for r in rr),mean_both_digit_mass=float(np.mean([r['first']+r['last'] for r in rr])),
          mean_target_relative_qk_shift=float(np.mean(delta)),positive_relative_qk_shift_pairs=sum(bool(x>0) for x in delta))
    return summary

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,required=True)
    parser.add_argument('--prior',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--graph-temp',type=Path,required=True)
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--threads',type=int,default=5)
    a=parser.parse_args()
    cfg=json.loads((a.assets/'config.json').read_text())
    records=json.loads((a.prior/'qk/inputs.json').read_text())
    old=list(csv.DictReader((a.prior/'qk/query_switch.csv').open()))
    old={(r['note_id'],int(r['target_slot'])):r for r in old if r['layer']=='11' and r['head']=='2'}
    assert len(records)==len(old)==64 and a.batch%2==0
    for p,q in zip(records[::2],records[1::2]):
        assert p['note_id']==q['note_id'] and p['target_slot']==0 and q['target_slot']==1
        assert p['key_positions']==q['key_positions'] and p['digit_ids']==q['digit_ids']
        assert len(p['ids'])==len(q['ids']) and sum(x!=y for x,y in zip(p['ids'],q['ids']))==1
    for r in records:
        assert all(r['ids'][k]==d for d,k in zip(r['digit_ids'],r['key_positions']))
    opts=ort.SessionOptions(); opts.intra_op_num_threads=a.threads; opts.enable_mem_pattern=False; opts.enable_cpu_mem_arena=False
    a.out.mkdir(parents=True,exist_ok=True)
    try:
        taps=build_graph(a.assets/'model.onnx',a.graph_temp,cfg)
        gc.collect()
        print('Graph built, loading',flush=True)
        sess=ort.InferenceSession(str(a.graph_temp),sess_options=opts,providers=['CPUExecutionProvider'])
        a.graph_temp.unlink()
        write_csv(a.out/'original_h3.csv',original_h3(sess,cfg,taps,a.prior))
        rows,attn=[],[]
        for start in range(0,len(records),a.batch):
            rr=records[start:start+a.batch]
            r,q=test(Run(sess,cfg,taps,[x['ids'] for x in rr]),rr)
            rows.extend(r); attn.extend(q)
            print('Done batch',start+len(rr),'/',len(records),flush=True)
        err=0
        for r in rows:
            if r['condition']=='clean':
                ref=old[r['note_id'],r['target_slot']]
                assert r['top_correct']==(ref['clean_top_is_target']=='True')
                err=max(err,abs(r['margin']-float(ref['clean_target_minus_other'])))
        assert err<1e-4,err
        summary=summarize(rows,attn)
        (a.out/'summary.json').write_text(json.dumps({'prior_clean_max_margin_difference':err,'conditions':summary},indent=2)+'\n')
        write_csv(a.out/'per_prompt.csv',rows)
        write_csv(a.out/'attention.csv',attn)
        for c,r in summary.items(): print(c,r)
    finally:
        a.graph_temp.unlink(missing_ok=True)

if __name__=='__main__': main()
