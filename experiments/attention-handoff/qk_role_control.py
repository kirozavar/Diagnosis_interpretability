"""Exploratory equal-position drug-query switch for the heads implicated by patching."""
import argparse
import csv
import json
from pathlib import Path
import tempfile
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from edge_necessity import graph,run_cases

# The identical-note drug switch isolates query sensitivity from positional/recency sensitivity.
TEMPLATES=[
  'The chart lists {a} for {x} days and {b} for {y} days.',
  'At follow-up, {a} was recorded for {x} days. {b} was recorded for {y} days.',
  'The two courses were {a} for {x} days and {b} for {y} days.',
  'History: {a} for {x} days, then {b} for {y} days.',
  'Two courses are recorded, {a} for {x} days and {b} for {y} days.',
  'The patient reports taking {a} for {x} days and taking {b} for {y} days.',
  'Treatment history shows {a} for {x} days. A separate course lists {b} for {y} days.',
  'Prior medication records: {a} for {x} days; {b} for {y} days.'
]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,default=Path('assets'))
    parser.add_argument('--out',type=Path,default=Path('qk'))
    parser.add_argument('--batch',type=int,default=8)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    t=Tokenizer.from_file(str(args.assets/'tokenizer.json'))
    cfg=json.loads((args.assets/'config.json').read_text())
    old=json.loads(Path('raw_patch_results.json').read_text())
    intro=old['languages']['en']['rows'][0]['prompts'][0].split('Note:',1)[0]
    names=['aspirin','insulin','ibuprofen','metformin','saline','warfarin','caffeine','morphine','vitamin','oxygen','zinc']
    names=[d for d in names if len(t.encode(' '+d,add_special_tokens=False).ids)==1]
    d1,d2=names[:2]
    all_notes=[]
    for i,tmpl in enumerate(TEMPLATES):
        for a,b in [(d1,d2),(d2,d1)]:
            for x,y in [(4,7),(7,4)]:
                note=tmpl.format(a=a,b=b,x=x,y=y)
                for target_index,drug in enumerate((a,b)):
                    full=intro+f'Note: {note}\nMedicine: {drug}\nDuration: '
                    ids=[cfg['bos_token_id'],*t.encode(full,add_special_tokens=False).ids]
                    digits=[t.encode(str(v),add_special_tokens=False).ids[0] for v in (x,y)]
                    places=[ids.index(d) for d in digits]
                    assert places==sorted(places) and all(ids.count(d)==1 for d in digits)
                    assert t.id_to_token(ids[-1])=='▁'
                    all_notes.append(dict(note_id=f'{i}-{a}-{x}',target_slot=target_index,drug=drug,
                                          amounts=[x,y],key_positions=places,digit_ids=digits,
                                          ids=ids,text=full))
    for a,b in zip(all_notes[::2],all_notes[1::2]):
        assert a['key_positions']==b['key_positions'] and len(a['ids'])==len(b['ids'])
        assert sum(u!=v for u,v in zip(a['ids'],b['ids']))==1
    opts=ort.SessionOptions();opts.intra_op_num_threads=6
    rows=[]
    with tempfile.TemporaryDirectory(prefix='gemma-qk-') as tmp:
        dst=Path(tmp)/'qk.onnx'
        taps,_=graph(args.assets/'model.onnx',dst,cfg['vocab_size'])
        sess=ort.InferenceSession(str(dst),sess_options=opts,providers=['CPUExecutionProvider'])
        dst.unlink()
        originals=old['languages']['en']['rows']
        original_inputs=[x for r in originals for x in r['input_ids']]
        rr=np.arange(len(original_inputs))
        answer=np.array([len(x)-1 for x in original_inputs])
        digit=np.array([r['digit_position'] for r in originals for _ in range(2)])
        tok_ids=np.array([r['choice_tokens'] for r in originals for _ in range(2)])
        def margin(z):
            return z[rr,tok_ids[rr,rr%2]]-z[rr,tok_ids[rr,1-rr%2]]
        run_original=run_cases(sess,cfg,original_inputs,taps)
        clean,origp,_=run_original()
        baseline=margin(clean)
        exact=np.max(np.abs(baseline-np.asarray([m for r in originals for m in r['clean_correct_minus_rival']])))
        assert exact<1e-5
        modes={'dominant_pair':[(11,(2,),answer,digit),(12,(1,),answer,digit)],
               'dominant_pair_plus_digit_to_colon':[(11,(2,),answer,digit),(12,(1,),answer,digit),(11,tuple(range(4)),answer-1,digit),(12,tuple(range(4)),answer-1,digit)]}
        checks={}
        for name, edges in modes.items():
            cut,_,test=run_original(edges)
            post=margin(cut)
            checks[name]=dict(mean_clean_margin=float(baseline.mean()),mean_margin_after=float(post.mean()),
                              mean_margin_loss=float((baseline-post).mean()),flips=int((post<0).sum()),
                              decreases=int((baseline>post).sum()),trials=len(rr),
                              post_margins=post.tolist(),checks=test)
        for l,h in [(11,2),(12,1)]:
            p0=origp[l][rr,h,answer,digit]
            checks[f'L{l}H{h}_original_direct_probability']=dict(mean=float(p0.mean()),min=float(p0.min()),max=float(p0.max()))
        (args.out/'selected_edges.json').write_text(json.dumps(checks,indent=2)+'\n')
        for start in range(0,len(all_notes),args.batch):
            records=all_notes[start:start+args.batch]
            run=run_cases(sess,cfg,[r['ids'] for r in records],taps)
            logits,attn,_=run()
            for j,r in enumerate(records):
                first,last=r['key_positions']
                cue=len(r['ids'])-1
                correct=r['digit_ids'][r['target_slot']]
                other=r['digit_ids'][1-r['target_slot']]
                for l in (11,12):
                    for head in range(cfg['num_attention_heads']):
                        prob=attn[l][j,head,cue]
                        a,b=float(prob[first]),float(prob[last])
                        qk=np.log(max(a,1e-40))-np.log(max(b,1e-40))
                        rows.append(dict(note_id=r['note_id'],target_slot=r['target_slot'],drug=r['drug'],
                                         layer=l,head=head,first_digit=r['amounts'][0],last_digit=r['amounts'][1],
                                         first_pos=first,last_pos=last,answer_pos=cue,first_probability=a,
                                         last_probability=b,first_minus_last_score=float(qk),
                                         clean_target_minus_other=float(logits[j,correct]-logits[j,other]),
                                         clean_top_is_target=bool(logits[j].argmax()==correct)))
    grouped={}
    for l in (11,12):
        for h in range(cfg['num_attention_heads']):
            rr=[r for r in rows if r['layer']==l and r['head']==h]
            first=rr[::2];last=rr[1::2]
            assert all(p['target_slot']==0 and q['target_slot']==1 and p['note_id']==q['note_id'] for p,q in zip(first,last))
            shift=np.array([p['first_minus_last_score']-q['first_minus_last_score'] for p,q in zip(first,last)])
            both=[i for i,(p,q) in enumerate(zip(first,last)) if p['clean_top_is_target'] and q['clean_top_is_target']]
            strong=np.array([shift[i] for i in both])
            grouped[f'L{l}H{h}']={
              'pairs':len(first),'target_digit_top_count':sum(r['clean_top_is_target'] for r in rr),
              'target_vs_rival_wins':sum(r['clean_target_minus_other']>0 for r in rr),
              'both_query_directions_top_correct':len(both),'mean_relative_qk_shift_when_changing_target':float(shift.mean()),
              'positive_relative_qk_shift_pairs':int((shift>0).sum()),
              'mean_paired_qk_shift_when_both_greedy_first_digits_correct':float(strong.mean()) if len(strong) else None,
              'n_queries_preferring_earlier_digit':sum(r['first_minus_last_score']>0 for r in rr),
              'n_queries_preferring_later_digit':sum(r['first_minus_last_score']<0 for r in rr),
              'mean_probability_to_either_candidate_digit':float(np.mean([r['first_probability']+r['last_probability'] for r in rr]))}
    with (args.out/'query_switch.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (args.out/'inputs.json').write_text(json.dumps(all_notes,ensure_ascii=False,indent=2)+'\n')
    (args.out/'summary.json').write_text(json.dumps(grouped,indent=2)+'\n')
    print(json.dumps(grouped,indent=2))

if __name__=='__main__': main()
