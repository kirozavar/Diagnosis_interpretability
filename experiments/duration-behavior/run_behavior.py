"""Generate exact durations from a pinned, unmodified Gemma 3 270M model."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
from tokenizers import Tokenizer


def prepare_graph(src,dst):
    m=onnx.load(str(src))
    head=m.graph.node[-1]
    assert head.name=='/lm_head/MatMul' and head.output[0]=='logits'
    source=head.input[0]
    head.input[0]='chosen_last_hidden'
    m.graph.node.insert(len(m.graph.node)-1, helper.make_node('GatherND',[source,'last_indices'],['chosen_last_hidden'],name='SelectLastNonPaddingToken'))
    m.graph.input.append(helper.make_tensor_value_info('last_indices',TensorProto.INT64,['batch_size',2]))
    v=m.graph.initializer
    assert len(v)
    original=m.graph.output[0]
    vocab=original.type.tensor_type.shape.dim[-1].dim_value
    original.CopyFrom(helper.make_tensor_value_info('logits',TensorProto.FLOAT,['batch_size', vocab or 262144]))
    onnx.save(m,str(dst))


def prompt(note,drug,lang,few):
    if lang=='bg':
        intro='Задача: От извлечението посочи само продължителността на приема на посоченото лекарство. Отговори с число и мерна единица. Ако няма данни за приема му, напиши NONE. Не използвай продължителността на симптомите.\n\n'
        block=lambda n,d: f'Извлечение: {n}\nЛекарство: {d}\nПродължителност:'
        examples=[('Приемът на лекарство А е продължил 12 седмици.','лекарство А','12 седмици'),
                  ('Лекарство Б е приемано. Болката е от два дни.','лекарство Б','NONE'),
                  ('Записан е прием на лекарство В общо 16 часа.','лекарство В','16 часа')]
    else:
        intro='Task: Report only how long the specified medicine was taken in the note. Answer with a number and time unit. If that medicine has no recorded duration, write NONE. Ignore how long symptoms lasted.\n\n'
        block=lambda n,d: f'Note: {n}\nMedicine: {d}\nDuration:'
        examples=[('Medicine A was taken for 12 weeks.','Medicine A','12 weeks'),
                  ('Medicine B was taken. Pain started two days ago.','Medicine B','NONE'),
                  ('Total treatment time for Medicine C was 16 hours.','Medicine C','16 hours')]
    return intro+(''.join(f'{block(n,d)} {a}\n\n' for n,d,a in examples) if few else '')+block(note,drug)


def infer(sess,cfg,tok,examples,limit):
    bos,eos,pad=cfg['bos_token_id'],cfg['eos_token_id'],cfg['pad_token_id']
    ids=[[bos]+tok.encode(r['prompt'],add_special_tokens=False).ids for r in examples]
    b=len(ids)
    assert max(map(len,ids))+limit<cfg['sliding_window']
    rng=np.arange(b,dtype=np.int64)
    cache={x.name:np.zeros((b,cfg['num_key_value_heads'],0,cfg['head_dim']),np.float32)
           for x in sess.get_inputs() if x.name.startswith('past_key_values.')}
    possible={x.name for x in sess.get_inputs()}
    patch_layers=[k.removeprefix('enable_') for k in possible if k.startswith('enable_')]
    outputs=[[] for _ in range(b)]
    finished=np.zeros(b,dtype=bool); reason=['max_tokens']*b
    initial=None
    for step in range(limit):
        width=max(len(x) for x in ids)
        seq=np.full((b,width),pad,np.int64); mask=np.zeros_like(seq); pos=np.zeros_like(seq)
        for i,row in enumerate(ids):
            seq[i,:len(row)]=row
            mask[i,:len(row)]=1
            pos[i,:len(row)]=np.arange(len(row))
        last=np.array([len(row)-1 for row in ids],np.int64)
        feed=dict(input_ids=seq,attention_mask=mask,position_ids=pos,last_indices=np.stack([rng,last],1),**cache)
        for l in patch_layers:
            feed[f'enable_{l}']=np.zeros((b,width,1),bool)
            feed[f'value_{l}']=np.zeros((b,1,cfg['hidden_size']),np.float32)
        logit=sess.run(['logits'],{k:v for k,v in feed.items() if k in possible})[0]
        if not step:
            initial=logit.copy()
        argmax=logit.argmax(axis=1)
        for i,k in enumerate(argmax):
            if finished[i]: continue
            if int(k)==eos:
                finished[i]=True; reason[i]='eos'; continue
            outputs[i].append(int(k))
            ids[i].append(int(k))
            full=tok.decode(outputs[i],skip_special_tokens=True)
            if chr(10) in full.lstrip():
                finished[i]=True; reason[i]='newline'
        if np.all(finished): break
    return [(tok.decode(out,skip_special_tokens=True),out,r) for out,r in zip(outputs,reason)], initial


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,default=Path('assets'))
    p.add_argument('--cases',type=Path,default=Path('cases.jsonl'))
    p.add_argument('--gold',type=Path,default=Path('gold.json'))
    p.add_argument('--out',type=Path,default=Path('predictions.jsonl'))
    p.add_argument('--max-new-tokens',type=int,default=14)
    p.add_argument('--batch-size',type=int,default=10)
    p.add_argument('--threads',type=int,default=6)
    args=p.parse_args()
    gold={(r['case_id'],r['lang']):r for r in json.loads(args.gold.read_text())}
    rows=[json.loads(line) for line in args.cases.read_text().splitlines() if line.strip()]
    cfg=json.loads((args.assets/'config.json').read_text())
    tok=Tokenizer.from_file(str(args.assets/'tokenizer.json'))
    rows_to_run=[]
    for mode in ('zero_shot','few_shot'):
        for r in rows:
            g=gold[r['case_id'],r['lang']]
            for variant,text in (('full',r['text']),('deleted',r['edited_text'])):
                rows_to_run.append({'case_id':r['case_id'],'lang':r['lang'],'mode':mode,'variant':variant,
                                    'prompt':prompt(text,g['target_drug'],r['lang'],mode=='few_shot')})
    options=ort.SessionOptions()
    options.intra_op_num_threads=args.threads
    with tempfile.TemporaryDirectory(prefix='gemma-behavior-') as tmp:
        graph=Path(tmp)/'last_logits.onnx'
        print('Preparing Gemma next-token graph',flush=True)
        prepare_graph(args.assets/'model.onnx',graph)
        sess=ort.InferenceSession(str(graph),sess_options=options,providers=['CPUExecutionProvider'])
        graph.unlink()
        # Verify that batching/padding and autoregressive continuation leave the greedy output unchanged.
        example=[rows_to_run[0],rows_to_run[-1]]
        paired, logits=infer(sess,cfg,tok,example,8)
        singles=[infer(sess,cfg,tok,[r],8) for r in example]
        assert [x[0][0][1] for x in singles]==[z[1] for z in paired], ([x[0][0] for x in singles],paired)
        diff=max(float(np.max(np.abs(s[1][0]-logits[i]))) for i,s in enumerate(singles))
        print(f'Batch-vs-single audit: same greedy answers; first-logit max |delta|={diff:.5g}',flush=True)
        with args.out.open('w',encoding='utf-8') as stream:
            for start in range(0,len(rows_to_run),args.batch_size):
                batch=rows_to_run[start:start+args.batch_size]
                values,_=infer(sess,cfg,tok,batch,args.max_new_tokens)
                for r,(output,completion_ids,stop) in zip(batch,values):
                    stream.write(json.dumps({**r,'output':output,'token_ids':completion_ids,'stop':stop},
                                            ensure_ascii=False)+'\n')
                stream.flush()
                print(f'Generated {min(len(rows_to_run),start+len(batch))}/{len(rows_to_run)}',flush=True)

if __name__=='__main__': main()
