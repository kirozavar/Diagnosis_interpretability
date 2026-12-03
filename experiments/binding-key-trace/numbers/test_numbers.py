"""Fresh amount contrasts: conditional digit readout, joint head graft and edge block."""
import argparse
import csv
import gc
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from graph_support import Runner, combined_graph, greedy, LAYERS, UNITS

CONTRASTS=(('2','8'),('3','9'),('5','6'),('14','41'),('14','17'))
TEMPLATES={'rep-01','rep-04','rep-07','rep-10'}

EXTRA_WORD_NUMBERS = {
    'fourteen':'14', 'seventeen':'17', 'forty-one':'41', 'forty one':'41',
    'четиринадесет':'14', 'четиринайсет':'14', 'седемнадесет':'17', 'седемнайсет':'17',
    'четиридесет и един':'41', 'четиридесет и една':'41', 'четиридесет и едно':'41',
}


def parse_amount(output, parse):
    first=output.splitlines()[0].strip().casefold() if output.splitlines() else ''
    result=parse(first)
    if result[0]!='malformed':
        return result
    for word,digit in EXTRA_WORD_NUMBERS.items():
        if first.startswith(word+' '):
            return parse(digit+first[len(word):])
    return result

def cases(templates, tok, cfg, prompt):
    out=[]
    with templates.open(encoding='utf-8') as f:
        rows=[x for x in csv.DictReader(f,delimiter='\t') if x['id'] in TEMPLATES]
    assert len(rows)==len(TEMPLATES)
    for lang in ('en','bg'):
        for family in CONTRASTS:
            for i,r in enumerate(rows):
                amounts=(family if i%2==0 else family[::-1])
                n_digits=len(amounts[0])
                unit=UNITS[lang][r['unit']]
                prompts=[];inputs=[];sources=[];prefix=[];notes=[]
                template=r['note_'+lang]
                assert template.count('{n}')==1
                for a in amounts:
                    note=template.format(n=a)
                    text=prompt(note,r['drug_'+lang],lang,False)
                    base=tok.encode(text,add_special_tokens=False)
                    target=tok.encode(text+f' {a} {unit}',add_special_tokens=False)
                    assert target.ids[:len(base.ids)]==base.ids
                    p_start=text.index(note)+template.index('{n}')
                    idx=[base.offsets.index((p_start+j,p_start+j+1)) for j in range(n_digits)]
                    assert [base.tokens[k] for k in idx]==list(a)
                    emitted=target.tokens[len(base.ids):]
                    assert emitted[:n_digits+1]==['▁',*a]
                    pidx=[[cfg['bos_token_id'],*base.ids,*target.ids[len(base.ids):len(base.ids)+1+j]] for j in range(n_digits)]
                    assert pidx[0][-1]==tok.token_to_id('▁')
                    assert all(pidx[j][-1]==tok.token_to_id(a[j-1]) for j in range(1,n_digits))
                    prompts.append(text); inputs.append([cfg['bos_token_id'],*base.ids]); sources.append([j+1 for j in idx]);prefix.append(pidx);notes.append(note)
                assert sources[0]==sources[1] and len(inputs[0])==len(inputs[1])
                assert [k for k,(u,v) in enumerate(zip(*inputs)) if u!=v]==[x for j,x in enumerate(sources[0]) if amounts[0][j]!=amounts[1][j]]
                out.append(dict(id=f"{lang}:{family[0]}-{family[1]}:{r['id']}",lang=lang,contrast='-'.join(family),
                                template=r['id'],unit=r['unit'],amounts=amounts,source=sources[0],
                                prefix=prefix,inputs=inputs,prompts=prompts,notes=notes))
    return out


def baseline(sess,cfg,taps,tok,rows,parse,b=10):
    for k in range(0,len(rows),b):
        rs=rows[k:k+b]
        raw=greedy(sess,cfg,taps,[x for r in rs for x in r['inputs']],tok,limit=9)
        for i,r in enumerate(rs):
            r['greedy_output']=raw[2*i:2*i+2]
            r['greedy_exact_correct']=[parse_amount(t,parse)[1:3]==(int(a),r['unit']) for a,t in zip(r['amounts'],r['greedy_output'])]
        print('greedy',rs[0]['lang'],k+len(rs),'/',len(rows),flush=True)


def intervention(sess,cfg,taps,tok,rows,position,b=10):
    out=[]; audit={}
    all_heads=tuple(range(cfg['num_attention_heads']))
    dominant={11:(2,),12:(1,)}
    digits=np.array([tok.token_to_id(str(d)) for d in range(10)],dtype=np.int64)
    assert len(np.unique(digits))==len(digits)
    for offset in range(0,len(rows),b):
        rr=rows[offset:offset+b]
        inputs=[x[position] for r in rr for x in r['prefix']]
        reader=Runner(sess,cfg,taps,inputs)
        i=reader.idx; peer=i^1
        clean,acts,prob=reader.run(captures=True,verify=True)
        assert np.isfinite(clean).all()
        identity,_,_=reader.run(patches={l:(h,acts[l]) for l,h in dominant.items()},verify=True)
        err=float(np.abs(identity-clean).max())
        assert err<1e-5,err
        audit[(rr[0]['lang'],position,offset)]=err
        true=np.asarray([int(a[position]) for r in rr for a in r['amounts']])
        rival=true[peer]
        is_distinct=true!=rival
        clean_rank=np.argmax(clean[:,digits],axis=1)
        clean_pair_margin=clean[i,digits[true]]-clean[i,digits[rival]]
        source=np.asarray([r['source'][position] for r in rr for _ in range(2)])
        src_all=np.asarray([r['source'] for r in rr for _ in range(2)])
        configs={
           'clean':({},{}),
           'graft_L11H2':({11:((2,),acts[11][peer])},{}),
           'graft_L12H1':({12:((1,),acts[12][peer])},{}),
           'graft_joint':({l:(h,acts[l][peer]) for l,h in dominant.items()},{}),
           'block_joint_matching_position':({}, {l:(h,source) for l,h in dominant.items()}),
           'block_all_heads_matching_position':({}, {l:(all_heads,source) for l in LAYERS}),
        }
        if len(set(map(len,src_all)))==1 and src_all.shape[1]==2:
            configs.update(
                block_joint_other_source_position=({}, {l:(h,src_all[:,1-position]) for l,h in dominant.items()}),
                block_joint_both_source_digits=({}, {l:(h,src_all) for l,h in dominant.items()}),
                block_all_heads_both_source_digits=({}, {l:(all_heads,src_all) for l in LAYERS}),
            )
        else:
            assert src_all.shape[1]==1
        whitespace=src_all[:,0]-1
        assert all(x[idx]==tok.token_to_id('▁') for x,idx in zip(inputs,whitespace))
        configs['block_all_heads_nearby_space_control']=({}, {l:(all_heads,whitespace) for l in LAYERS})
        for name,(p,e) in configs.items():
            logits=clean if name=='clean' else reader.run(patches=p,edges=e,verify=True)[0]
            assert np.isfinite(logits).all()
            digit_scores=logits[:,digits]
            top=np.argmax(digit_scores,axis=1)
            pred_ids=np.argmax(logits,axis=1)
            for a,x in enumerate(true):
                c=rr[a//2]; g=a%2
                eligible=all(c['greedy_exact_correct']) and bool(np.all(clean_rank[2*(a//2):2*(a//2)+2]==true[2*(a//2):2*(a//2)+2]))
                pref=c['amounts'][g][:position]
                pr=c['amounts'][1-g][:position]
                margin=float(digit_scores[a,x]-digit_scores[a,rival[a]]) if is_distinct[a] else None
                clean_margin=float(clean_pair_margin[a]) if is_distinct[a] else None
                true_minus_best_other=float(digit_scores[a,x]-np.max(np.delete(digit_scores[a],x)))
                out.append(dict(lang=c['lang'],contrast=c['contrast'],case_id=c['id'],position=position+1,unit=c['unit'],eligible=eligible,
                                amount=int(c['amounts'][g]),donor_amount=int(c['amounts'][1-g]),target_digit=int(x),
                                rival_digit=int(rival[a]) if is_distinct[a] else None,distinct=bool(is_distinct[a]),
                                teacher_forced_prefix=pref,donor_prefix=pr,prefixes_equal=(pref==pr),
                                query_position=int(reader.last[a]),source_positions=';'.join(str(k) for k in c['source']),
                                condition=name,top_among_0_to_9=int(top[a]),top_vocab=tok.decode([int(pred_ids[a])],skip_special_tokens=False),
                                true_rank_among_digits=int(1+(digit_scores[a]>digit_scores[a,x]).sum()),
                                clean_pair_margin=clean_margin,post_pair_margin=margin,
                                margin_loss=(clean_margin-margin if margin is not None else None),true_minus_best_other_digit=true_minus_best_other,
                                clean_digit_top_is_true=bool(clean_rank[a]==x),greedy_exact_correct=c['greedy_exact_correct'][g],
                                **{f'logit_{k}':float(v) for k,v in enumerate(digit_scores[a])}))
        print('interventions',rr[0]['lang'],'query digit',position+1,'cases',offset+len(rr),'/',len(rows),flush=True)
    return out,[dict(lang=l,position=j+1,case_batch_start=k,identity_absmax=v) for (l,j,k),v in audit.items()]


def summarise(out):
    groups=[]
    keys=('lang','contrast','position','condition')
    for key in sorted({tuple(r[k] for k in keys) for r in out}):
        rr=[r for r in out if tuple(r[k] for k in keys)==key]
        for subset in ('all','eligible'):
            rs=rr if subset=='all' else [r for r in rr if r['eligible']]
            m=[r['post_pair_margin'] for r in rs if r['distinct']]
            cl=[r['clean_pair_margin'] for r in rs if r['distinct']]
            losses=[a-b for a,b in zip(cl,m)]
            assigned={}
            for r in rs:
                assigned.setdefault(r['case_id'],[]).append(r)
            complete=[a for a in assigned.values() if len(a)==2]
            init=sum(r['clean_digit_top_is_true'] for r in rs)
            pref=[r['top_among_0_to_9'] for r in rs]
            groups.append(dict(**dict(zip(keys,key)),subset=subset,n_arms=len(rs),n_pairs=len(complete),initial_true_digit_top=init,
                               true_top=sum(r['top_among_0_to_9']==r['target_digit'] for r in rs),
                               true_full_vocab_top=sum(r['top_vocab']==str(r['target_digit']) for r in rs),
                               n_distinct=len(m),pair_margin_true_wins=sum(x>0 for x in m),
                               pairwise_flip_arms=sum(a>0>b for a,b in zip(cl,m)),
                               pairwise_both_directions_flip_pairs=sum(all(x['distinct'] and x['clean_pair_margin']>0>x['post_pair_margin'] for x in p) for p in complete),
                               mean_clean_pair_margin=float(np.mean(cl)) if cl else None,
                               mean_post_pair_margin=float(np.mean(m)) if m else None,
                               mean_pair_margin_loss=float(np.mean(losses)) if losses else None,
                               true_minus_best_other_digit=float(np.mean([r['true_minus_best_other_digit'] for r in rs])) if rs else None,
                               **{f'top_{k}_count':pref.count(k) for k in range(10)}))
    return groups



def save_reports(out, rows, checks, outputs):
    groups=summarise(outputs)
    data=dict(baseline=[{k:v for k,v in r.items() if k not in ('inputs','prefix')} for r in rows if 'greedy_output' in r],
              self_patch_checks=checks,groups=groups)
    fresh=out/'summary.json.tmp'
    fresh.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    fresh.replace(out/'summary.json')
    for n,x in [('per_arm.csv',outputs),('groups.csv',groups)]:
        if not x:
            continue
        fresh=out/(n+'.tmp')
        with fresh.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=x[0]);w.writeheader();w.writerows(x)
        fresh.replace(out/n)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--behavior-zip',type=Path,required=True)
    p.add_argument('--templates',type=Path,default=Path(__file__).with_name('base_templates.tsv'))
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('results'))
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--wait-for',type=Path)
    p.add_argument('--validate-data',action='store_true')
    a=p.parse_args()
    if a.wait_for and not a.wait_for.is_file():
        p.error(f'stage marker absent: {a.wait_for}')
    sys.path.insert(0,str(a.behavior_zip.resolve()))
    from run_behavior import prompt
    from score_behavior import parse_output
    cfg=json.loads((a.assets/'config.json').read_text())
    tok=Tokenizer.from_file(str(a.assets/'tokenizer.json'))
    rows=cases(a.templates,tok,cfg,prompt)
    if a.validate_data:
        print(f'{len(rows)} pairs and {sum(2*len(r["amounts"][0]) for r in rows)} conditioned prediction positions validated')
        return
    a.out.mkdir(parents=True,exist_ok=True)
    checks=[]; outputs=[]
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=a.threads
    opt.enable_cpu_mem_arena=False
    opt.enable_mem_pattern=False
    with tempfile.TemporaryDirectory(prefix='gemma-amount-order-') as tmp:
        graph=Path(tmp)/'amounts.onnx'
        print('building joint intervention graph',flush=True)
        taps=combined_graph(a.assets/'model.onnx',graph,cfg)
        gc.collect()
        sess=ort.InferenceSession(str(graph),sess_options=opt,providers=['CPUExecutionProvider'])
        graph.unlink()
        for lang in ('en','bg'):
            selected=[r for r in rows if r['lang']==lang]
            baseline(sess,cfg,taps,tok,selected,parse_output)
            save_reports(a.out,rows,checks,outputs)
            singles=[r for r in selected if len(r['source'])==1]
            doubles=[r for r in selected if len(r['source'])==2]
            for batch,j in [(singles,0),(doubles,0),(doubles,1)]:
                rr,cc=intervention(sess,cfg,taps,tok,batch,j)
                outputs.extend(rr); checks.extend(cc)
                save_reports(a.out,rows,checks,outputs)
        del sess

if __name__=='__main__':
    main()
