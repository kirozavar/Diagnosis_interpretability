"""Measure matched cue offsets, conditioned margins, and exact greedy outputs."""
import argparse,csv,gc,hashlib,json,re
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto as TP,helper as H
import onnxruntime as ort
from tokenizers import Tokenizer

def instrument(src,dst,cfg):
    m=onnx.load(str(src),load_external_data=False);g=m.graph
    n={x.name:x for x in g.node}
    lm=g.node[-1];assert lm.name=='/lm_head/MatMul' and lm.op_type=='MatMul'
    final,weight=lm.input;v=cfg['vocab_size'];d=cfg['head_dim']
    lm.input[0]='chosen_last_hidden'
    g.node.insert(len(g.node)-1,H.make_node('GatherND',[final,'last_indices'],[lm.input[0]]))
    g.node.append(H.make_node('GatherND',[final,'previous_indices'],['previous_hidden']))
    g.node.append(H.make_node('MatMul',['previous_hidden',weight],['previous_logits']))
    mm=n['/model/layers.11/self_attn/MatMul'];assert mm.op_type=='MatMul'
    g.node.append(H.make_node('GatherND',[mm.output[0],'qk_indices'],['candidate_scores']))
    g.node.append(H.make_node('Transpose',[mm.input[1]],['probe_K_by_position'],perm=[0,1,3,2]))
    g.node.append(H.make_node('GatherND',['probe_K_by_position','key_indices'],['candidate_keys']))
    for name,sh in [('last_indices',['B',2]),('previous_indices',['B',2]),('qk_indices',['B',2,4]),('key_indices',['B',2,3])]:
        g.input.append(H.make_tensor_value_info(name,TP.INT64,sh))
    del g.output[:]
    for name,sh in [('logits',['B',v]),('previous_logits',['B',v]),('candidate_scores',['B',2]),('candidate_keys',['B',2,d])]:
        g.output.append(H.make_tensor_value_info(name,TP.FLOAT,sh))
    onnx.save(m,str(dst))

class Run:
    def __init__(self,sess,cfg):
        self.s,self.c=sess,cfg
        self.names={x.name for x in sess.get_inputs()}
    def eval(self,inputs,keys=None):
        B,T=len(inputs),max(map(len,inputs))
        i=np.arange(B);end=np.array([len(x)-1 for x in inputs])
        a=np.full((B,T),self.c['pad_token_id'],np.int64); mask=np.zeros_like(a); pos=np.zeros_like(a)
        for j,r in enumerate(inputs):
            a[j,:len(r)]=r;mask[j,:len(r)]=1;pos[j,:len(r)]=np.arange(len(r))
        k=np.zeros((B,2),np.int64) if keys is None else np.asarray(keys,np.int64)
        ib=np.broadcast_to(i[:,None],k.shape); h=np.full_like(k,2); e=np.broadcast_to(end[:,None],k.shape)
        feed=dict(input_ids=a,attention_mask=mask,position_ids=pos,last_indices=np.column_stack([i,end]),
                  previous_indices=np.column_stack([i,end-1]),qk_indices=np.stack([ib,h,e,k],-1),
                  key_indices=np.stack([ib,h,k],-1))
        for n in self.names:
            if n.startswith('past_key_values.'):
                feed[n]=np.zeros((B,self.c['num_key_value_heads'],0,self.c['head_dim']),np.float32)
        outs=['logits'] if keys is None else ['logits','previous_logits','candidate_scores','candidate_keys']
        return self.s.run(outs,{k:v for k,v in feed.items() if k in self.names})

WORD_NUM={'4':4,'7':7,'four':4,'seven':7,'четири':4,'седем':7}
PAT=re.compile(r'^([47]|four|seven|четири|седем)\s+(days|дни)[.!]?$',re.I)
def greedy(run,cfg,tok,rows,first,second,limit=10):
    eos=cfg['eos_token_id'];eos=set(eos if isinstance(eos,list) else [eos])
    starts=[r['ids'][:-1] for r in rows]; gs=[[] for _ in rows];live=[]
    def add(i,t):
        if t in eos:return False
        gs[i].append(t)
        return '\n' not in tok.decode(gs[i],skip_special_tokens=True).lstrip('\n')
    for i,r in enumerate(rows):
        if not add(i,int(first[i])):continue
        if first[i]==r['ids'][-1]:
            if add(i,int(second[i])):live.append(i)
        else:live.append(i)
    for _ in range(limit):
        if not live:break
        pred=run.eval([starts[i]+gs[i] for i in live])[0].argmax(1)
        live=[i for i,t in zip(live,pred) if add(i,int(t)) and len(gs[i])<limit]
    return [tok.decode(g,skip_special_tokens=True) for g in gs]

def validate(rows,tok):
    rows_by={}
    assert len(rows)==len({r['id'] for r in rows})
    for r in rows:
        key=(r['lang'],r['cohort'],r['base_id'],r['target_slot'])
        rr=rows_by.setdefault(key,{})
        assert r['arm'] not in rr;rr[r['arm']]=r
        assert tok.id_to_token(r['ids'][-1])=='▁'
        assert [r['ids'][j] for j in r['key_positions']]==r['digit_ids']
    assert len(rows_by)==96
    configs=None
    for groups in rows_by.values():
        u=groups['bare']
        tags={(r['arm'],r['cue_shift'],r['category'],r['phrase_id']) for r in groups.values()}
        configs=tags if configs is None else configs
        assert configs==tags
        assert sorted({r['cue_shift'] for r in groups.values()})==[0,6,13,20]
        for d in (6,13,20):
            assert sum(r['cue_shift']==d for r in groups.values())>=3
        for r in groups.values():
            assert len(r['ids'])-len(u['ids'])==r['cue_shift']
            e=u['key_positions'][-1]+1
            assert u['key_positions']==r['key_positions'] and r['ids'][:e]==u['ids'][:e]
            assert u['drug']==r['drug'] and u['text'].splitlines()[-2:]==r['text'].splitlines()[-2:]
    return rows_by

def archive(path):
    if path is None:return {},{}
    prev={}; outputs={}
    for c in ('original','fresh'):
        r=json.loads((path/'data'/f'{c}.json').read_text())
        by={x['id']:x for x in r if x['arm']=='bare'}
        with (path/'results'/f'{c}_bare_greedy.csv').open(encoding='utf-8') as f:
            for a in csv.DictReader(f):
                u=by[a['id']]
                assert u['text'] not in prev
                prev[u['text']]=(u['ids'],a['full_greedy'],a['exact_correct']=='True')
        with (path/'results'/f'{c}_mechanistic.csv').open(encoding='utf-8') as f:
            for a in csv.DictReader(f):
                if a['arm']=='bare':
                    u=by[a['id']]
                    outputs[u['text']]=(float(a['clean_margin']),float(a['clean_L11H2_target_minus_rival_qk']))
    return prev,outputs

def write_csv(p,rows):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def hash_file(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main(a):
    rows=json.loads(a.inputs.read_text());cfg=json.loads((a.assets/'config.json').read_text())
    tok=Tokenizer.from_file(str(a.assets/'tokenizer.json'))
    validate(rows,tok)
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'frozen_inputs.json').write_text(json.dumps({k:hash_file(v) for k,v in [('inputs',a.inputs),('plan',a.plan),('code',Path(__file__))]},indent=2))
    old,oldmechanism=archive(a.reference)
    g=a.out/'temporary.onnx'
    opts=ort.SessionOptions();opts.intra_op_num_threads=a.threads;opts.enable_cpu_mem_arena=False;opts.enable_mem_pattern=False
    data=[]; keys_by={}; err=0.; replay_m=0.; replay_q=0.; same_text=0
    try:
        instrument(a.assets/'model.onnx',g,cfg);gc.collect()
        s=ort.InferenceSession(str(g),sess_options=opts,providers=['CPUExecutionProvider']);g.unlink()
        call=Run(s,cfg)
        for arm,d in sorted({(r['arm'],r['cue_shift']) for r in rows},key=lambda p:(p[1],p[0])):
            grp=[r for r in rows if r['arm']==arm]
            cat=grp[0]['category']
            assert len(grp)==96
            # Keep similar lengths together per language and record activations before generation.
            grp.sort(key=lambda r:(r['lang'],len(r['ids']),r['id']))
            for start in range(0,len(grp),a.batch):
                rr=grp[start:start+a.batch];i=np.arange(len(rr));idx=np.array([r['target_slot'] for r in rr])
                logits,prev,q,k=call.eval([r['ids'] for r in rr],[r['key_positions'] for r in rr])
                first=prev.argmax(1); second=logits.argmax(1)
                # Independent check of the first-token shortcut using truly unextended prompts.
                if start==0 or start+a.batch>=len(grp):
                    fresh=call.eval([r['ids'][:-1] for r in rr])[0]
                    e=float(np.max(np.abs(fresh-prev)));err=max(err,e)
                    np.testing.assert_array_equal(fresh.argmax(1),first)
                    assert e<2e-4,e
                guesses=greedy(call,cfg,tok,rr,first,second)
                for j,(r,t) in enumerate(zip(rr,guesses)):
                    a1,b1=r['digit_ids'][idx[j]],r['digit_ids'][1-idx[j]]
                    m=float(logits[j,a1]-logits[j,b1]); qk=float(q[j,idx[j]]-q[j,1-idx[j]])
                    truth=int(r['amounts'][idx[j]])
                    p=PAT.fullmatch(t.strip().split('\n',1)[0].strip().casefold())
                    y=bool(p and WORD_NUM[p.group(1).lower()]==truth)
                    key=(r['lang'],r['cohort'],r['base_id'],r['target_slot'])
                    if cat=='bare':
                        keys_by[key]=k[j].copy()
                        if old:
                            z=old[r['text']]
                            assert z[0]==r['ids'] and z[2]==y
                            same_text+=z[1]==t
                            z=oldmechanism[r['text']]
                            replay_m=max(replay_m,abs(z[0]-m)); replay_q=max(replay_q,abs(z[1]-qk))
                    else:np.testing.assert_allclose(keys_by[key],k[j],atol=2e-6,rtol=0.)
                    data.append(dict(**{n:r[n] for n in ('id','base_id','lang','cohort','template','target_slot','arm','category','cue_shift','phrase_id')},
                        margin=m,qk_margin=qk,top_digit_correct=bool(second[j]==a1),exact_correct=y,full_greedy=t,
                        answer_position=len(r['ids'])-1,first_digit_position=r['key_positions'][0],second_digit_position=r['key_positions'][1]))
                write_csv(a.out/'per_prompt_checkpoint.csv',data)
                print(arm,d,start+len(rr),'/',len(grp),flush=True)
        assert len(data)==len(rows)
        write_csv(a.out/'per_prompt.csv',data)
        (a.out/'audit.json').write_text(json.dumps(dict(prefix_shortcut_max_logit_error=err,archived_bare_same_greedy_text=same_text,
             archived_bare_margin_replay_error=replay_m,archived_bare_qk_replay_error=replay_q,
             unchanged_L11_candidate_keys=True),indent=2))
    finally:g.unlink(missing_ok=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['inputs','assets','plan','out']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--reference',type=Path);p.add_argument('--batch',type=int,default=32)
    p.add_argument('--threads',type=int,default=7)
    a=p.parse_args();main(a)
