"""Fresh bilingual digit-pair replication of Gemma 3 270M duration-head interventions."""
import argparse
import csv
import json
from pathlib import Path
import tempfile
import gc
import sys
import numpy as np
import onnx
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
import onnxruntime as ort
from tokenizers import Tokenizer

LAYERS=(11,12)
HEADS={11:2,12:1}
UNITS={'en':dict(day='days',week='weeks',hour='hours',month='months'),
       'bg':dict(day='дни',week='седмици',hour='часа',month='месеца')}


def combined_graph(source,dest,cfg):
    """Retain the original mask; optionally set chosen logits to -inf and patch pre-o_proj head slices."""
    m=onnx.load(str(source),load_external_data=False)
    g=m.graph
    head=g.node[-1]
    assert head.name=='/lm_head/MatMul'
    src=head.input[0]; head.input[0]='rep_answer_hidden'
    g.node.insert(len(g.node)-1,H.make_node('GatherND',[src,'last_indices'],[head.input[0]]))
    width=cfg['num_attention_heads']*cfg['head_dim']
    del g.output[:]
    g.output.append(H.make_tensor_value_info('logits',TP.FLOAT,['b',cfg['vocab_size']]))
    g.input.append(H.make_tensor_value_info('last_indices',TP.INT64,['b',2]))
    g.initializer.append(NH.from_array(np.array(-np.inf,np.float32),'rep_negative_infinity'))
    taps={}
    for l in LAYERS:
        lookup={n.name:(i,n) for i,n in enumerate(g.node)}
        parents={o:n for n in g.node for o in n.output}
        i,n=lookup[f'/model/layers.{l}/self_attn/Softmax']
        assert n.op_type=='Softmax' and parents[n.input[0]].op_type=='Add'
        old=n.input[0]; n.input[0]=f'rep_scores_{l}'
        g.node.insert(i,H.make_node('Where',[f'rep_edge_{l}','rep_negative_infinity',old],[n.input[0]]))
        taps[l]={'prob':n.output[0]}
        g.input.append(H.make_tensor_value_info(f'rep_edge_{l}',TP.BOOL,['b','heads','q','k']))
        g.output.append(H.make_tensor_value_info(n.output[0],TP.FLOAT,['b','heads','q','k']))
        lookup={n.name:(i,n) for i,n in enumerate(g.node)}
        i,n=lookup[f'/model/layers.{l}/self_attn/o_proj/MatMul']
        orig=n.input[0]
        reshape=parents[orig]
        transpose=parents[reshape.input[0]]
        perm=next(list(a.ints) for a in transpose.attribute if a.name=='perm')
        assert reshape.op_type=='Reshape' and transpose.op_type=='Transpose' and perm==[0,2,1,3]
        assert parents[transpose.input[0]].op_type=='MatMul'
        assert list(next(a for a in g.initializer if a.name==n.input[1]).dims)==[width,cfg['hidden_size']]
        rep=f'rep_heads_{l}'
        n.input[0]=rep
        g.node.insert(i,H.make_node('Where',[f'rep_enable_{l}',f'rep_values_{l}',orig],[rep]))
        g.input.append(H.make_tensor_value_info(f'rep_enable_{l}',TP.BOOL,['b','t',width]))
        g.input.append(H.make_tensor_value_info(f'rep_values_{l}',TP.FLOAT,['b',1,width]))
        for output in (orig,rep):
            g.output.append(H.make_tensor_value_info(output,TP.FLOAT,['b','t',width]))
        taps[l].update(raw=orig,replacement=rep)
    onnx.save(m,str(dest))
    return taps


class Runner:
    def __init__(self, sess,cfg,taps,inputs):
        self.sess=sess
        self.taps=taps
        self.b=len(inputs); self.w=max(map(len,inputs))
        self.h=cfg['num_attention_heads']; self.d=cfg['head_dim']
        self.idx=np.arange(self.b)
        self.last=np.array([len(x)-1 for x in inputs],dtype=np.int64)
        ids=np.full((self.b,self.w),cfg['pad_token_id'],np.int64)
        pos=np.zeros_like(ids); mask=np.zeros_like(ids)
        for i,x in enumerate(inputs):
            ids[i,:len(x)]=x; pos[i,:len(x)]=np.arange(len(x));mask[i,:len(x)]=1
        self.base=dict(input_ids=ids,position_ids=pos,attention_mask=mask,
                       last_indices=np.column_stack([self.idx,self.last]))
        for node in sess.get_inputs():
            if node.name.startswith('past_key_values.'):
                self.base[node.name]=np.zeros((self.b,cfg['num_key_value_heads'],0,self.d),np.float32)
        allowed={n.name for n in sess.get_inputs()}
        self.base={k:v for k,v in self.base.items() if k in allowed}

    def run(self, patches=None, edges=None, captures=False, verify=False):
        patches=patches or {};edges=edges or {}
        feed=self.base.copy()
        request=['logits']
        for l,t in self.taps.items():
            enable=np.zeros((self.b,self.w,self.h*self.d),bool)
            vals=np.zeros((self.b,1,self.h*self.d),np.float32)
            block=np.zeros((self.b,self.h,self.w,self.w),bool)
            if l in patches:
                heads,source=patches[l]
                vals[:,0]=source
                for h in heads:
                    enable[self.idx,self.last,h*self.d:(h+1)*self.d]=True
            if l in edges:
                heads,keys=edges[l]
                assert np.all((keys>=0)&(keys<self.last))
                for h in heads:
                    block[self.idx,h,self.last,keys]=True
            feed.update({f'rep_enable_{l}':enable,f'rep_values_{l}':vals,f'rep_edge_{l}':block})
            if captures or verify:
                request += [t['raw'],t['prob']]
            if verify:
                request += [t['replacement']]
        outs=dict(zip(request,self.sess.run(request,feed)))
        if not (verify or captures):
            return outs['logits'],{},{}
        acts={l:outs[t['raw']][self.idx,self.last] for l,t in self.taps.items()}
        probs={l:outs[t['prob']] for l,t in self.taps.items()}
        if verify:
            for l,t in self.taps.items():
                enable,val,block=[feed[f'rep_{c}_{l}'] for c in ('enable','values','edge')]
                assert np.array_equal(outs[t['replacement']],np.where(enable,val,outs[t['raw']]))
                a=probs[l]
                assert a.shape==block.shape and np.isfinite(a).all() and np.count_nonzero(a[block])==0
                assert np.max(np.abs(a[self.idx,:,self.last,:].sum(axis=-1)-1))<5e-6
        return outs['logits'],acts,probs


def cases(dataset, tok, cfg, prompt):
    with dataset.open(encoding='utf-8') as f:
        rows=list(csv.DictReader(f,delimiter='\t'))
    assert len({r['id'] for r in rows})==len(rows)
    out={}
    for lang in ('en','bg'):
        pairs=[]
        for i,r in enumerate(rows):
            amounts=[4,7] if i%2==0 else [7,4]
            unit=UNITS[lang][r['unit']]
            assert r['note_'+lang].count('{n}')==1
            texts=[prompt(r['note_'+lang].format(n=n),r['drug_'+lang],lang,False) for n in amounts]
            def encode(x):
                return tok.encode(x,add_special_tokens=False).ids
            pref=[encode(x) for x in texts]
            completions=[encode(t+f' {n} {unit}') for t,n in zip(texts,amounts)]
            assert all(c[:len(p)]==p for c,p in zip(completions,pref))
            cont=[c[len(p):] for c,p in zip(completions,pref)]
            j=next(j for j,(u,v) in enumerate(zip(*cont)) if u!=v)
            targets=[x[j] for x in cont]
            ids=[[cfg['bos_token_id'],*p,*c[:j]] for p,c in zip(pref,cont)]
            assert len(ids[0])==len(ids[1])
            dif=[k for k,(u,v) in enumerate(zip(*ids)) if u!=v]
            assert len(dif)==1 and [x[dif[0]] for x in ids]==targets
            assert [tok.decode([x]).strip() for x in targets]==[str(n) for n in amounts]
            assert all(tok.decode(x[dif[0]+1:dif[0]+8]).lstrip().startswith(unit) for x in ids)
            pairs.append({'id':r['id'],'unit':r['unit'],'drug':r['drug_'+lang],'amounts':amounts,
                          'prompts':texts,'prompt_ids':[[cfg['bos_token_id'],*x] for x in pref],'input_ids':ids,
                          'digit':dif[0],'target_tokens':targets})
        out[lang]=pairs
    return out


def greedy(sess,cfg,taps,inputs,tok,limit=9):
    raw=[[] for _ in inputs]
    tokens=[list(x) for x in inputs]
    stop=[False]*len(inputs)
    for _ in range(limit):
        logits,_,_=Runner(sess,cfg,taps,tokens).run()
        for i,t in enumerate(logits.argmax(axis=-1)):
            if stop[i]:
                continue
            if t==cfg['eos_token_id']:
                stop[i]=True
                continue
            raw[i].append(int(t)); tokens[i].append(int(t))
            if '\n' in tok.decode(raw[i],skip_special_tokens=True).lstrip():
                stop[i]=True
        if all(stop):
            break
    return [tok.decode(x,skip_special_tokens=True) for x in raw]


def analyze(sess,cfg,taps,pairs,tok,parse_output,lang,batch_pairs):
    heads_list={'L11H2':{11:(2,)},'L12H1':{12:(1,)},
                'L11H2_L12H1':{11:(2,),12:(1,)},'L11H3_control':{11:(3,)}}
    masks_list={**heads_list,'all_heads_both':{l:tuple(range(cfg['num_attention_heads'])) for l in LAYERS}}
    allrows=[]; trial=[]; checks=[]
    for offset in range(0,len(pairs),batch_pairs):
        pp=pairs[offset:offset+batch_pairs]
        input_ids=[x for c in pp for x in c['input_ids']]
        reader=Runner(sess,cfg,taps,input_ids)
        clean,acts,prob=reader.run(captures=True,verify=True)
        i=reader.idx; swap=i^1
        chosen=np.array([k for c in pp for k in c['target_tokens']])
        peer=chosen[swap]
        cleanmargin=clean[i,chosen]-clean[i,peer]
        span=cleanmargin+cleanmargin[swap]
        ident,_,_=reader.run(patches={l:(tuple(range(reader.h)),acts[l]) for l in LAYERS},verify=True)
        iderr=float(np.max(np.abs(clean-ident)))
        assert iderr<1e-5,iderr
        digit=np.asarray([c['digit'] for c in pp for _ in range(2)])
        generation=greedy(sess,cfg,taps,[x for c in pp for x in c['prompt_ids']],tok)
        validarm=[]
        for j,c in enumerate(pp):
            gens=generation[2*j:2*j+2]
            correct=[parse_output(y)[1:3]==(a,c['unit']) for y,a in zip(gens,c['amounts'])]
            margin_ok=bool(np.all(cleanmargin[2*j:2*j+2]>0))
            eligible=margin_ok and all(correct)
            validarm.extend([eligible]*2)
            allrows.append({'lang':lang,'case_id':c['id'],'unit':c['unit'],'amounts':c['amounts'],
                            'digit':c['digit'],'answer_position':int(reader.last[2*j]),
                            'greedy_output':gens,'greedy_exact_correct':correct,'clean_correct_margin':cleanmargin[2*j:2*j+2].tolist(),
                            'clean_argmax_token':np.argmax(clean[2*j:2*j+2],axis=1).tolist(),
                            'two_way_correct':margin_ok,'eligible':eligible})
        conditions=[('sufficiency',k,v,digit) for k,v in heads_list.items()]
        conditions += [('necessity',k,v,digit) for k,v in masks_list.items()]
        conditions += [('necessity','all_heads_nearby_space_control',masks_list['all_heads_both'],digit-1)]
        for kind,name,sel,keys in conditions:
            if kind=='sufficiency':
                patched,_,pts=reader.run(patches={l:(h,acts[l][swap]) for l,h in sel.items()},verify=True)
                direction=-1
                mask_check=None
            else:
                patched,_,pts=reader.run(edges={l:(h,keys) for l,h in sel.items()},verify=True)
                direction=1
                l0=min(sel)
                mask_check=max(float(np.max(pts[l][i,h,reader.last,keys])) for l,hs in sel.items() for h in hs)
                assert mask_check==0
                untouched=set(range(reader.h))-set(sel[l0])
                for h in untouched:
                    assert np.array_equal(pts[l0][:,h],prob[l0][:,h])
            post=patched[i,chosen]-patched[i,peer]
            shift=cleanmargin-post
            for j,c in enumerate(pp):
                for arm in (0,1):
                    a=2*j+arm
                    trial.append(dict(lang=lang,case_id=c['id'],amount=c['amounts'][arm],intervention=kind,
                                      condition=name,eligible=validarm[a],clean_correct_margin=float(cleanmargin[a]),
                                      post_correct_margin=float(post[a]),signed_shift=float(shift[a]),
                                      clean_donor_recovery=float(shift[a]/span[a]) if span[a]>0 else None,
                                      flip=bool(post[a]<0),source_masked_prob_max=mask_check))
        checks.append(dict(lang=lang,case_batch_start=offset,identity_absmax=iderr))
        print(lang,'processed pairs',offset+len(pp),'/',len(pairs),flush=True)
    return allrows,trial,checks


def summarize(rows,trials):
    summary=[]
    for lang in ('en','bg'):
        clean=[x for x in rows if x['lang']==lang]
        if not clean:
            continue
        summary.append(dict(lang=lang,n_pairs=len(clean),both_margins_correct=sum(x['two_way_correct'] for x in clean),
                            exact_greedy_arms=sum(sum(x['greedy_exact_correct']) for x in clean),
                            exact_greedy_pairs=sum(all(x['greedy_exact_correct']) for x in clean),
                            eligible_pairs=sum(x['eligible'] for x in clean)))
    groups=[]
    for lang,kind,cond in sorted({(x['lang'],x['intervention'],x['condition']) for x in trials}):
        rr=[x for x in trials if (x['lang'],x['intervention'],x['condition'])==(lang,kind,cond)]
        for subset in ('all','eligible'):
            r=rr if subset=='all' else [x for x in rr if x['eligible']]
            rec=[x['clean_donor_recovery'] for x in r if x['clean_donor_recovery'] is not None]
            flips=sum(x['flip'] and x['clean_correct_margin']>0 for x in r)
            group=dict(lang=lang,intervention=kind,condition=cond,subset=subset,n_arms=len(r),
                       clean_correct_arms=sum(x['clean_correct_margin']>0 for x in r),
                       post_correct_arms=sum(x['post_correct_margin']>0 for x in r),
                       toward_donor_flips=flips,n_pairs_both_flip=sum(
                           all(x['flip'] and x['clean_correct_margin']>0 for x in r if x['case_id']==k)
                           for k in {x['case_id'] for x in r}),
                       mean_shift=float(np.mean([x['signed_shift'] for x in r])) if r else None,
                       clean_mean_margin=float(np.mean([x['clean_correct_margin'] for x in r])) if r else None,
                       post_mean_margin=float(np.mean([x['post_correct_margin'] for x in r])) if r else None,
                       mean_recovery=float(np.mean(rec)) if rec else None)
            for a in (4,7):
                ar=[x['post_correct_margin']*(1 if a==4 else -1) for x in r if x['amount']==a]
                group[f'mean_logit4_minus_logit7_in_{a}_arm']=float(np.mean(ar)) if ar else None
            groups.append(group)
    return summary,groups


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--behavior-zip',type=Path,required=True)
    p.add_argument('--data',type=Path,default=Path(__file__).with_name('fresh_pairs.tsv'))
    p.add_argument('--out',type=Path,default=Path(__file__).parent/'results')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--batch-pairs',type=int,default=6)
    p.add_argument('--only-language',choices=('en','bg'))
    p.add_argument('--validate-data',action='store_true')
    a=p.parse_args()
    sys.path.insert(0,str(a.behavior_zip.resolve()))
    from run_behavior import prompt
    from score_behavior import parse_output
    cfg=json.loads((a.assets/'config.json').read_text())
    tok=Tokenizer.from_file(str(a.assets/'tokenizer.json'))
    allcases=cases(a.data,tok,cfg,prompt)
    if a.validate_data:
        print({lang:len(x) for lang,x in allcases.items()}, 'validated')
        return
    a.out.mkdir(parents=True,exist_ok=True)
    effects=[]; baselines=[]; checks=[]
    def write():
        baseline, groups=summarize(baselines,effects)
        report=dict(prompt='In-language original zero-shot prompt; all synthetic positive-only 4/7 minimal pairs.',
                    eligibility='Both exact (amount, unit) greedy and both positive clean 4-v-7 comparison margins.',
                    baseline=baseline,group_metrics=groups,checks=checks,cases=baselines)
        (a.out/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
        for filename,recs in [('per_arm.csv',effects),('group_summary.csv',groups)]:
            if recs:
                with (a.out/filename).open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=recs[0].keys());writer.writeheader();writer.writerows(recs)
    session_opts=ort.SessionOptions()
    session_opts.intra_op_num_threads=a.threads
    session_opts.enable_mem_pattern=False
    session_opts.enable_cpu_mem_arena=False
    with tempfile.TemporaryDirectory(prefix='duration-replication-') as d:
        path=Path(d)/'replication.onnx'
        print('Building joined head-patch and edge-mask ONNX graph',flush=True)
        taps=combined_graph(a.assets/'model.onnx',path,cfg)
        gc.collect()
        sess=ort.InferenceSession(str(path),sess_options=session_opts,providers=['CPUExecutionProvider'])
        path.unlink()
        for lang,c in allcases.items():
            if a.only_language and lang!=a.only_language:
                continue
            b,t,v=analyze(sess,cfg,taps,c,tok,parse_output,lang,a.batch_pairs)
            baselines.extend(b); effects.extend(t); checks.extend(v)
            write()
        del sess
    print(summarize(baselines,effects)[0],flush=True)

if __name__=='__main__':
    main()
