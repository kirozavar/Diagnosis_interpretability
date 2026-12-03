"""Reciprocal raw MLP-branch output patching, gated on a held-out extraction baseline."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
from tokenizers import Tokenizer

from run_behavior import infer, prepare_graph, prompt
from score_behavior import parse_output
from transcoder_eval import tests as trans_tests

LAYERS=(6,8)
HELDOUT={'case-07','case-08','case-10','case-11','case-13','case-15','case-16','case-20'}
UNITS={
 'bg':{'day':'дни','hour':'часа','week':'седмици','month':'месеца'},
 'en':{'day':'days','hour':'hours','week':'weeks','month':'months'},
}


def gating(metrics):
    index={(r['mode'],r['lang'],r['variant'],r['split']):r['correct'] for r in metrics['groups']}
    chosen={}
    for lang in ('bg','en'):
        modes=('zero_shot','few_shot')
        def dev_score(m):
            # Prioritize total exact duration and NONE accuracy, break ties by positive accuracy.
            a=index[m,lang,'full','development']; b=index[m,lang,'deleted','development']
            return (a+b,a)
        mode=max(modes,key=dev_score)
        held=[index[mode,lang,v,'holdout'] for v in ('full','deleted')]
        chosen[lang]={'mode':mode,'held_out_full':held[0],'held_out_deleted':held[1],
                      'eligible':min(held)>=6,'development_full':index[mode,lang,'full','development'],
                      'positive_only_eligible':held[0]>=6 and index[mode,lang,'full','development']>=9}
    return chosen


def prepare_patch_graph(src,dst):
    temp=dst.with_name('before_patch.onnx')
    prepare_graph(src,temp)
    m=onnx.load(str(temp))
    temp.unlink()
    hooks={}
    for l in LAYERS:
        lookup=[(i,n) for i,n in enumerate(m.graph.node) if n.name==f'/model/layers.{l}/Add_1']
        assert len(lookup)==1
        i,n=lookup[0]
        hook=n.input[1]
        assert '/post_feedforward_layernorm/' in hook
        hooks[l]=hook
        pre=[q.output[0] for q in m.graph.node if q.name==f'/model/layers.{l}/pre_feedforward_layernorm/Mul_1']
        assert len(pre)==1
        hooks['input',l]=pre[0]
        m.graph.output.append(helper.make_tensor_value_info(pre[0],TensorProto.FLOAT,['batch','tokens',640]))
        n.input[1]=f'patched_{l}'
        m.graph.node.insert(i,helper.make_node('Where',[f'enable_{l}',f'value_{l}',hook],[f'patched_{l}']))
        m.graph.input.append(helper.make_tensor_value_info(f'enable_{l}', TensorProto.BOOL,['batch','tokens',1]))
        m.graph.input.append(helper.make_tensor_value_info(f'value_{l}', TensorProto.FLOAT,['batch',1,640]))
        m.graph.output.append(helper.make_tensor_value_info(hook,TensorProto.FLOAT,['batch','tokens',640]))
    onnx.save(m,str(dst))
    return hooks


def model_run(sess,cfg,examples,hooks,patch=None):
    batch=len(examples); length=max(len(x) for x in examples)
    seq=np.full((batch,length),cfg['pad_token_id'],np.int64)
    mask=np.zeros_like(seq); pos=np.zeros_like(seq)
    for i,x in enumerate(examples):
        seq[i,:len(x)]=x;mask[i,:len(x)]=1;pos[i,:len(x)]=np.arange(len(x))
    last=np.stack([np.arange(batch),np.array([len(x)-1 for x in examples])],1)
    feed={}
    for n in sess.get_inputs():
        if n.name.startswith('past_key_values.'):
            feed[n.name]=np.zeros((batch,cfg['num_key_value_heads'],0,cfg['head_dim']),np.float32)
    feed.update(input_ids=seq,attention_mask=mask,position_ids=pos,last_indices=last)
    for l in LAYERS:
        enabled=np.zeros((batch,length,1),bool)
        values=np.zeros((batch,1,cfg['hidden_size']),np.float32)
        if patch and patch[0]==l:
            positions,raw=patch[1:]
            enabled[np.arange(batch), positions, 0]=True
            values[:,0]=raw
        feed[f'enable_{l}']=enabled;feed[f'value_{l}']=values
    outputs=sess.run(['logits',*hooks.values()],{k:v for k,v in feed.items() if k in {i.name for i in sess.get_inputs()}})
    return outputs[0],dict(zip(hooks,outputs[1:]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,default=Path('assets'))
    p.add_argument('--metrics',type=Path,default=Path('metrics.json'))
    p.add_argument('--out',type=Path,default=Path('raw_patch_results.json'))
    p.add_argument('--with-transcoder',action='store_true')
    args=p.parse_args()
    gate=gating(json.loads(args.metrics.read_text()))
    print('Gate:',gate,flush=True)
    enabled=[l for l,v in gate.items() if v['positive_only_eligible']]
    if not enabled:
        args.out.write_text(json.dumps({'baseline_gate':gate,'patches':'not_run'},indent=2)+'\n')
        return
    rows=[json.loads(line) for line in Path('cases.jsonl').read_text(encoding='utf-8').splitlines()]
    gold={(r['case_id'],r['lang']):r for r in json.loads(Path('gold.json').read_text())}
    cfg=json.loads((args.assets/'config.json').read_text())
    tok=Tokenizer.from_file(str(args.assets/'tokenizer.json'))
    def cases_for(lang,holdout):
        relevant=sorted([r for r in rows if r['lang']==lang and (r['case_id'] in HELDOUT)==holdout],key=lambda r:r['case_id'])
        note_rows=[]
        for i,r in enumerate(relevant):
            g=gold[r['case_id'],lang]
            amounts=(4,7) if i%2==0 else (7,4)
            texts=[]
            unit=UNITS[lang][r['unit']]
            few=gate[lang]['mode']=='few_shot'
            for v in amounts:
                head='за' if lang=='bg' else 'for'
                note=r['text'][:r['start']]+f'{head} {v} {unit}'+r['text'][r['end']:]
                texts.append(prompt(note,g['target_drug'],lang,few))
            pids=[tok.encode(q,add_special_tokens=False).ids for q in texts]
            assert len(pids[0])==len(pids[1])
            dif=[j for j,(a,b) in enumerate(zip(*pids)) if a!=b]
            assert len(dif)==1, (r['case_id'],lang,dif)
            completions=[tok.encode(texts[j]+f' {v} {unit}',add_special_tokens=False).ids for j,v in enumerate(amounts)]
            before=[c[len(pids[j]):] for j,c in enumerate(completions)]
            assert all(c[:len(pids[j])]==pids[j] for j,c in enumerate(completions))
            dif_out=next(j for j,(a,b) in enumerate(zip(*before)) if a!=b)
            candidates=tuple(v[dif_out] for v in before)
            assert all(str(a) in tok.decode([c]) for a,c in zip(amounts,candidates))
            ids=[[cfg['bos_token_id'],*pids[j],*before[j][:dif_out]] for j in range(2)]
            note_rows.append(dict(case_id=r['case_id'],amounts=amounts,unit=unit,unit_standard=r['unit'],prompts=texts,
                                  input_ids=ids,digit_position=dif[0]+1,choice_tokens=candidates))
        return note_rows
    configs={lang:cases_for(lang,True) for lang in enabled}
    options=ort.SessionOptions(); options.intra_op_num_threads=6
    with tempfile.TemporaryDirectory(prefix='gemma-raw-patch-') as tmp:
        path=Path(tmp)/'raw_patch.onnx'
        print('Preparing readout and raw-patch hooks',flush=True)
        hooks=prepare_patch_graph(args.assets/'model.onnx',path)
        sess=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
        path.unlink()
        all_rows={}
        for lang,t in configs.items():
            inputs=[x for r in t for x in r['input_ids']]
            clean,branches=model_run(sess,cfg,inputs,hooks)
            pair_count=len(t)
            indices=np.arange(len(inputs))
            comparison=np.asarray([r['choice_tokens'] for r in t for _ in range(2)])
            correct=np.array([comparison[i,i%2] for i in indices])
            incorrect=np.array([comparison[i,1-i%2] for i in indices])
            receiver_margin=clean[indices,correct]-clean[indices,incorrect]
            greedy=[]
            for start in range(0,len(inputs),8):
                ex=[{'prompt':q} for r in t for q in r['prompts']][start:start+8]
                gen,_=infer(sess,cfg,tok,ex,10)
                greedy.extend(x[0] for x in gen)
            for i,r in enumerate(t):
                r['greedy_output']=greedy[2*i:2*i+2]
                r['greedy_both_correct']=all(parse_output(g)[1:3]==(a,r['unit_standard']) for g,a in zip(r['greedy_output'],r['amounts']))
            authorized=[int(i) for i in range(pair_count) if min(receiver_margin[2*i:2*i+2])>0 and t[i]['greedy_both_correct']]

            print(lang,'both clean numeric arms win',len(authorized),'/',pair_count,flush=True)
            out={'clean_both_wins':len(authorized),'n_pairs':pair_count,'rows':t,'tested':len(authorized)>=6}
            for i,r in enumerate(t):
                r['clean_correct_minus_rival']=receiver_margin[2*i:2*i+2].tolist()
            if len(authorized)<6:
                all_rows[lang]=out
                continue
            donor=indices^1
            effects=[]
            trans_out=[]
            if args.with_transcoder:
                dev_cases=cases_for(lang,False)
                dev_inputs=[z for d in dev_cases for z in d['input_ids']]
                _,dev_branches=model_run(sess,cfg,dev_inputs,hooks)
            for l in LAYERS:
                for kind,positions in [('duration_digit',np.array([r['digit_position'] for r in t for _ in range(2)])),
                                       ('answer_cue',np.array([len(x)-1 for x in inputs])),
                                       ('before_duration',np.array([r['digit_position']-3 for r in t for _ in range(2)]))]:
                    # Same-case self-patch validates identity before measuring donor transfer.
                    check,_=model_run(sess,cfg,inputs,hooks,(l,positions,branches[l][indices,positions]))
                    exact=float(np.max(np.abs(check-clean)))
                    assert exact<1e-4, exact
                    changed,_=model_run(sess,cfg,inputs,hooks,(l,positions,branches[l][donor,positions]))
                    patched_donor_margin=changed[indices,incorrect]-changed[indices,correct]
                    delta=patched_donor_margin+receiver_margin
                    ok=np.repeat(np.isin(np.arange(len(t)),authorized),2)
                    effects.append(dict(layer=l,position=kind,self_patch_max_logit_error=exact,
                                        eligible_signed_changes=delta[ok].tolist(),eligible_median=float(np.median(delta[ok])),
                                        eligible_mean=float(np.mean(delta[ok])),eligible_positive=int((delta[ok]>0).sum()),
                                        eligible_flips=int((patched_donor_margin[ok]>0).sum()),eligible_n=int(ok.sum()),
                                        all_signed_changes=delta.tolist()))
                    if args.with_transcoder and kind in ('duration_digit','answer_cue'):
                        dev_pos=np.array([r['digit_position'] for r in dev_cases for _ in range(2)]) if kind=='duration_digit' else np.array([len(x)-1 for x in dev_inputs])
                        readouts,features=trans_tests(sess,cfg,model_run,hooks,l,kind,positions,dev_pos,args.assets,inputs,
                                                      branches,dev_branches,comparison,ok,receiver_margin)
                        trans_out.append({'layer':l,'position':kind,'readouts':readouts,'discovery_features':features})

            out['effects']=effects
            if args.with_transcoder: out['error_preserving_transcoder']=trans_out
            all_rows[lang]=out
    args.out.write_text(json.dumps({'baseline_gate':gate,'languages':all_rows},ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__': main()
