"""Reciprocal digit-position resid_pre patches in all Gemma 3 270M decoder blocks."""
import argparse
import csv
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

def graph(src,dst,count,width,vocab,full=False):
    m=onnx.load(str(src))
    nets=m.graph.node
    # A single dynamic switch preserves the same graph for all modes and layers.
    taps=[]
    touched=[]
    for l in range(count):
        ref=[n for n in nets if n.name==f'/model/layers.{l}/input_layernorm/Cast']
        assert len(ref)==1
        raw=ref[0].input[0]
        expected='/model/embed_tokens/Mul_output_0' if l==0 else f'/model/layers.{l-1}/Add_1_output_0'
        assert raw==expected,(l,raw,expected)
        affected=[]
        for i,n in enumerate(nets):
            for j,name in enumerate(n.input):
                if name==raw:
                    if n.op_type == 'Shape': continue
                    assert n.name.startswith(f'/model/layers.{l}/'), (l,n.name,n.op_type)
                    n.input[j]=f'resid_patched_{l}'
                    affected.append((i,n.name))
        assert affected
        touched.append({'layer':l,'source':raw,'all_consumers':[name for _,name in affected]})
        start=affected[0][0]
        m.graph.initializer.append(numpy_helper.from_array(np.array([l],np.int64),f'layer_index_{l}'))
        nets.insert(start,helper.make_node('Gather',['enable_layers',f'layer_index_{l}'],[f'active_{l}'],axis=0,name=f'LayerEnabled_{l}'))
        nets.insert(start+1,helper.make_node('And',[f'active_{l}','patch_mask'],[f'choice_{l}'],name=f'CombineMasks_{l}'))
        nets.insert(start+2,helper.make_node('Where',[f'choice_{l}','patch_values',raw],[f'resid_patched_{l}'],name=f'ReplaceResidPre_{l}'))
        taps.append((raw,f'capture_resid_pre_{l}'))
    head=nets[-1]
    assert head.name=='/lm_head/MatMul' and head.output[0]=='logits'
    source=head.input[0]
    head.input[0]='chosen_last_hidden'
    nets.insert(len(nets)-1, helper.make_node('GatherND',[source,'last_indices'],['chosen_last_hidden'],name='SelectLastNonPaddingToken'))
    for raw,tap in taps:
        node=helper.make_node('Identity',[raw],[tap],name=tap) if full else helper.make_node('GatherND',[raw,'capture_indices'],[tap],name=tap)
        nets.append(node)
    for label,typ,shape in [
        ('last_indices',TensorProto.INT64,['batch',2]),('capture_indices',TensorProto.INT64,['batch',2]),
        ('enable_layers',TensorProto.BOOL,[count]),('patch_mask',TensorProto.BOOL,['batch','tokens',1]),
        ('patch_values',TensorProto.FLOAT,['batch',1,width])]:
        m.graph.input.append(helper.make_tensor_value_info(label,typ,shape))
    del m.graph.output[:]
    m.graph.output.append(helper.make_tensor_value_info('logits',TensorProto.FLOAT,['batch',vocab]))
    for _,tap in taps:
        m.graph.output.append(helper.make_tensor_value_info(tap,TensorProto.FLOAT,['batch','tokens',width] if full else ['batch',width]))
    onnx.save(m,str(dst))
    return touched


class Backend:
    def __init__(self, sess, cfg, inputs):
        self.sess=sess
        self.cfg=cfg
        self.n=len(inputs)
        self.length=max(map(len,inputs))
        self.rows=np.arange(self.n,dtype=np.int64)
        seq=np.full((self.n,self.length),cfg['pad_token_id'],np.int64)
        attention=np.zeros_like(seq)
        pos=np.zeros_like(seq)
        for i,row in enumerate(inputs):
            seq[i,:len(row)]=row
            attention[i,:len(row)]=1
            pos[i,:len(row)]=np.arange(len(row),dtype=np.int64)
        self.base=dict(input_ids=seq,attention_mask=attention,position_ids=pos,
                       last_indices=np.column_stack([self.rows,[len(row)-1 for row in inputs]]))
        self.valid={x.name for x in sess.get_inputs()}
        for name in self.valid:
            if name.startswith('past_key_values.'):
                self.base[name]=np.zeros((self.n,cfg['num_key_value_heads'],0,cfg['head_dim']),np.float32)

    def evaluate(self, positions, l=None, data=None, capture=False):
        choices=np.zeros(self.cfg['num_hidden_layers'],bool)
        mask=np.zeros((self.n,self.length,1),bool)
        values=np.zeros((self.n,1,self.cfg['hidden_size']),np.float32)
        if l is not None:
            choices[l]=True
            mask[self.rows,positions,0]=True
            values[:,0]=data
        feed=dict(self.base, enable_layers=choices,patch_mask=mask,patch_values=values,
                  capture_indices=np.column_stack([self.rows,positions]))
        read=['logits']
        if capture:
            read.extend(f'capture_resid_pre_{i}' for i in range(len(choices)))
        out=self.sess.run(read,{k:v for k,v in feed.items() if k in self.valid})
        return out[0],out[1:]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,default=Path('assets'))
    p.add_argument('--previous',type=Path,default=Path('raw_patch_results.json'))
    p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--threads',type=int,default=6)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    old=json.loads(args.previous.read_text())
    cases=old['languages']['en']['rows']
    assert len(cases)==8 and all(c['greedy_both_correct'] for c in cases)
    cfg=json.loads((args.assets/'config.json').read_text())
    inputs=[x for c in cases for x in c['input_ids']]
    pos=np.array([c['digit_position'] for c in cases for _ in range(2)])
    for i,c in enumerate(cases):
        a,b=c['input_ids']
        assert len(a)==len(b) and [j for j,(u,v) in enumerate(zip(a,b)) if u!=v]==[c['digit_position']]
        assert a[c['digit_position']]==c['choice_tokens'][0] and b[c['digit_position']]==c['choice_tokens'][1]
    rows=np.arange(len(pos))
    donor=rows^1
    tokens=np.asarray([c['choice_tokens'] for c in cases for _ in (0,1)])
    recv_id=tokens[rows,rows%2]
    donor_id=tokens[rows,1-rows%2]
    def margin(logits):
        return logits[rows,recv_id]-logits[rows,donor_id]
    options=ort.SessionOptions()
    options.intra_op_num_threads=args.threads
    with tempfile.TemporaryDirectory(prefix='gemma-resid-control-') as tmp:
        path=Path(tmp)/'sweep.onnx'
        print('Preparing graph with all resid_pre hooks',flush=True)
        checks=graph(args.assets/'model.onnx',path,cfg['num_hidden_layers'],cfg['hidden_size'],cfg['vocab_size'])
        sess=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
        path.unlink()
        backend=Backend(sess,cfg,inputs)
        clean,pre=backend.evaluate(pos,capture=True)
        first=margin(clean)
        before=np.asarray([m for c in cases for m in c['clean_correct_minus_rival']])
        assert np.allclose(first,before,atol=2e-5,rtol=0),(first,before)
        ideal=margin(clean[donor])
        assert np.all(first>0) and np.all(ideal<0)
        prefix=pos-1
        prefix_clean,prefix_pre=backend.evaluate(prefix,capture=True)
        assert np.array_equal(clean,prefix_clean)
        all_results=[]; per=[]
        for l in range(cfg['num_hidden_layers']):
            swapped,_=backend.evaluate(pos,l,pre[l][donor])
            prediction=margin(swapped)
            identity,_=backend.evaluate(pos,l,pre[l])
            identity_error=float(np.max(np.abs(identity-clean)))
            assert identity_error<1e-5,(l,identity_error)
            assert np.array_equal(prefix_pre[l],prefix_pre[l][donor])
            placebo,_=backend.evaluate(prefix,l,prefix_pre[l][donor])
            prefix_error=float(np.max(np.abs(placebo-clean)))
            assert prefix_error<1e-5,(l,prefix_error)
            delta=swapped-clean[donor]
            recovery=(first-prediction)/(first-ideal)
            rec=dict(layer=l,mean_recipient_margin=float(prediction.mean()),median_recipient_margin=float(np.median(prediction)),
                     min_recipient_margin=float(prediction.min()),max_recipient_margin=float(prediction.max()),
                     flips=int((prediction<0).sum()),directions=len(prediction),
                     mean_recovery=float(recovery.mean()),mean_margin_shift_toward_donor=float((first-prediction).mean()),
                     donor_full_vocab_max_abs_error=float(np.max(np.abs(delta))),
                     donor_full_vocab_mean_abs_error=float(np.mean(np.abs(delta))),
                     same_top_token_as_donor=int((swapped.argmax(1)==clean[donor].argmax(1)).sum()),
                     self_patch_max_abs_error=identity_error,prefix_patch_max_abs_error=prefix_error)
            print(rec,flush=True)
            all_results.append(rec)
            for i,k in enumerate(rows):
                per.append(dict(layer=l,case_id=cases[i//2]['case_id'],unit=cases[i//2]['unit'],
                                recipient_amount=cases[i//2]['amounts'][i%2],donor_amount=cases[i//2]['amounts'][1-i%2],
                                digit_position=int(pos[i]),clean_recipient_margin=float(first[i]),clean_donor_margin=float(ideal[i]),
                                patched_recipient_margin=float(prediction[i]),recovery_fraction=float(recovery[i]),
                                recipient_digit_logit=float(swapped[k,recv_id[k]]),donor_digit_logit=float(swapped[k,donor_id[k]]),flipped=bool(prediction[i]<0)))
            if l==0:
                assert rec['flips']==len(inputs)
                assert rec['donor_full_vocab_max_abs_error']<1e-5,rec
        summary={'layer_numbering':'zero-based; resid_pre is the unnormalized input to decoder block',
                 'mean_clean_recipient_margin':float(first.mean()),'mean_true_donor_margin':float(ideal.mean()),
                 'previous_baseline_margin_max_abs_error':float(np.max(np.abs(first-before))),
                 'pairs':len(cases),'directions':len(inputs),'layers':all_results,'graph_hooks':checks}
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    for name,v in [('layer_sweep',all_results),('per_pair',per)]:
        with (args.out/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=v[0]);w.writeheader();w.writerows(v)

if __name__=='__main__': main()
