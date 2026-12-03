"""Mirror sweep at the answer and check every intervening token for relay effects."""
import argparse
import csv
import json
from pathlib import Path
import tempfile
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from resid_sweep import graph,Backend

def csvout(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,default=Path('assets'))
    p.add_argument('--previous',type=Path,default=Path('raw_patch_results.json'))
    p.add_argument('--digit-csv',type=Path,default=Path('digit_per_pair.csv'))
    p.add_argument('--out',type=Path,default=Path('sweep'))
    p.add_argument('--threads',type=int,default=6)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    old=json.loads(args.previous.read_text())
    cases=old['languages']['en']['rows']
    cfg=json.loads((args.assets/'config.json').read_text())
    t=Tokenizer.from_file(str(args.assets/'tokenizer.json'))
    inputs=[x for c in cases for x in c['input_ids']]
    pos=np.array([c['digit_position'] for c in cases for _ in range(2)])
    last=np.array([len(row)-1 for row in inputs])
    rows=np.arange(len(pos))
    donor=rows^1
    tokens=np.asarray([c['choice_tokens'] for c in cases for _ in (0,1)])
    recv_id=tokens[rows,rows%2]; donor_id=tokens[rows,1-rows%2]
    for i,c in enumerate(cases):
        a,b=c['input_ids']
        assert len(a)==len(b) and [j for j,(u,v) in enumerate(zip(a,b)) if u!=v]==[c['digit_position']]
        assert t.id_to_token(a[-3])=='Duration' and t.id_to_token(a[-2])==':' and t.id_to_token(a[-1])=='▁'
        assert t.id_to_token(a[c['digit_position']+1]).lstrip('▁')==c['unit']
    flips=[x for x in csv.DictReader(args.digit_csv.open()) if int(x['layer'])==12]
    split={}
    for d in ('4','7'):
        z=[x for x in flips if x['donor_amount']==d]
        split[f'{"7" if d=="4" else "4"}_to_{d}']={'flips':sum(x['flipped']=='True' for x in z),'n':len(z),
                                                       'mean_margin':float(np.mean([float(x['patched_recipient_margin']) for x in z]))}
    print('Digit L12',split,flush=True)
    options=ort.SessionOptions(); options.intra_op_num_threads=args.threads
    def margin(logits):
        return logits[rows,recv_id]-logits[rows,donor_id]
    with tempfile.TemporaryDirectory(prefix='gemma-position-sweep-') as tmp:
        path=Path(tmp)/'position.onnx'
        print('Preparing graph',flush=True)
        graph(args.assets/'model.onnx',path,cfg['num_hidden_layers'],cfg['hidden_size'],cfg['vocab_size'],full=True)
        sess=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
        path.unlink()
        backend=Backend(sess,cfg,inputs)
        clean,pre=backend.evaluate(last,capture=True)
        first=margin(clean)
        before=np.asarray([m for c in cases for m in c['clean_correct_minus_rival']])
        assert np.allclose(first,before,atol=2e-5,rtol=0)
        ideal=margin(clean[donor])
        assert np.all(first>0) and np.all(ideal<0)
        layer_stats=[]; per=[]; relay=[]
        def sample(role,l,positions,full,collect):
            active=positions>=0
            safe=np.where(active,positions,last)
            vals=np.where(active[:,None],pre[l][donor,safe],pre[l][rows,safe])
            swapped,_=backend.evaluate(safe,l,vals)
            patched=margin(swapped)
            recovery=(first-patched)/(first-ideal)
            if full and l in (0,11,12,13,17):
                check,_=backend.evaluate(safe,l,pre[l][rows,safe])
                assert np.array_equal(check,clean),(role,l)
            if l==0 and role!='digit':
                assert np.array_equal(swapped,clean),role
            if full:
                layer_stats.append({'role':role,'layer':l,'directions':int(active.sum()),
                                    'flips':int((patched[active]<0).sum()),
                                    'mean_margin':float(patched[active].mean()),'mean_recov':float(recovery[active].mean()),
                                    'donor_argmax_matches':int((swapped[active].argmax(1)==clean[donor[active]].argmax(1)).sum())})
            for i in np.flatnonzero(active):
                c=cases[i//2]
                collect.append(dict(role=role,layer=l,case_id=c['case_id'],receiver_amount=c['amounts'][i%2],
                                    donor_amount=c['amounts'][1-i%2],position=int(positions[i]),
                                    from_digit=int(positions[i]-pos[i]),from_answer=int(last[i]-positions[i]),
                                    token=t.id_to_token(inputs[i][positions[i]]),
                                    clean_margin=float(first[i]),patched_margin=float(patched[i]),
                                    clean_donor_margin=float(ideal[i]),recovery=float(recovery[i]),flipped=bool(patched[i]<0)))
        main_roles={'answer_space':last,'cue_colon':last-1,'cue_Duration':last-2,'time_unit':pos+1}
        for role,positions in main_roles.items():
            for l in range(18):
                sample(role,l,positions,True,per)
            print(f'Finished 18-layer {role}',flush=True)
        offsets=range(3,int(max(last-pos)))
        # Cover every other intervening token individually in the hypothesized transfer window.
        for l in (11,12,13):
            for d in offsets:
                q=last-d
                active=q>pos+1
                if np.any(active):
                    sample('intervening_scan',l,np.where(active,q,-1),False,relay)
            print(f'Finished individual intervening tokens at L{l}',flush=True)
        csvout(args.out/'layer_sweeps.csv',layer_stats)
        csvout(args.out/'per_direction_sweeps.csv',per)
        csvout(args.out/'intervening_scan.csv',relay)
        # Aggregate candidate relay positions on all contexts sharing each answer-relative offset.
        summaries=[]
        for l in (11,12,13):
            groups=[x for x in [*relay,*per] if x['layer']==l and x['from_digit']>0 and x['role']!='answer_space']
            for d in sorted({x['from_answer'] for x in groups}):
                rr=[r for r in groups if r['from_answer']==d]
                n=len(rr)
                # If two token roles coincide in rare pairs, count only once.
                k={(r['case_id'],r['receiver_amount']):r for r in rr};rr=list(k.values());n=len(rr)
                if n:
                    summaries.append({'layer':l,'from_answer':d,'n_directions':n,'flips':sum(r['flipped'] for r in rr),
                                      'mean_recovery':float(np.mean([r['recovery'] for r in rr])),
                                      'max_abs_recovery':float(max(abs(r['recovery']) for r in rr)),
                                      'tokens':sorted({r['token'] for r in rr})})
        result={'mean_clean_margin':float(first.mean()),'mean_donor_margin':float(ideal.mean()),
                'pairs':len(cases),'directions':len(inputs),'digit_L12_by_direction':split,
                'what_answer_means':'last input, the fixed whitespace prefix preceding either output digit',
                'layer_sweeps':layer_stats,'relay_summaries':summaries}
        (args.out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__': main()
