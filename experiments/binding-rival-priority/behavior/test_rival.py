"""L10H3 rival-edge and value-only interventions through free greedy decoding."""
import argparse,csv,gc,json,re
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as H,numpy_helper as NH,TensorProto as TP
import onnxruntime as ort
from tokenizers import Tokenizer

MODES=('clean','rival_edge','rival_value','nearby_edge')
def graph(src,dst,cfg):
    m=onnx.load(str(src),load_external_data=False);g=m.graph
    nd={x.name:x for x in g.node}
    att=lambda l,n:nd[f'/model/layers.{l}/self_attn/{n}']
    sm=att(10,'Softmax'); raw=sm.input[0]; p=sm.output[0]
    ctx=att(10,'MatMul_1')
    producers={y:n for n in g.node for y in n.output}
    clean_p=producers[ctx.input[0]]
    assert clean_p.op_type=='Where' and p in clean_p.input
    g.initializer.extend([NH.from_array(np.array(-np.inf,np.float32),'probe_inf'),
                          NH.from_array(np.array(0.,np.float32),'probe_zero')])
    sm.input[0]='probe_renormalized_scores'
    i=next(i for i,n in enumerate(g.node) if n.name==sm.name)
    g.node.insert(i,H.make_node('Where',['edge_mask','probe_inf',raw],[sm.input[0]]))
    i=next(i for i,n in enumerate(g.node) if n.name==ctx.name)
    actual=ctx.input[0];ctx.input[0]='probe_value_weights'
    g.node.insert(i,H.make_node('Where',['value_mask','probe_zero',actual],[ctx.input[0]]))
    lm=g.node[-1];assert lm.name=='/lm_head/MatMul'
    f,w=lm.input;lm.input[0]='chosen_last_hidden'
    g.node.insert(len(g.node)-1,H.make_node('GatherND',[f,'last_indices'],[lm.input[0]]))
    g.node.append(H.make_node('GatherND',[f,'previous_indices'],['previous_hidden']))
    g.node.append(H.make_node('MatMul',['previous_hidden',w],['previous_logits']))
    p11=att(11,'Softmax').output[0]
    g.node.append(H.make_node('GatherND',[p11,'digit_indices'],['digit_attention']))
    def V(n,t,s):return H.make_tensor_value_info(n,t,s)
    for n,t,s in [('edge_mask',TP.BOOL,['B','H','T','T']),('value_mask',TP.BOOL,['B','H','T','T']),
                  ('last_indices',TP.INT64,['B',2]),('previous_indices',TP.INT64,['B',2]),('digit_indices',TP.INT64,['B',2,4])]:
        g.input.append(V(n,t,s))
    del g.output[:]
    for n,s in [('logits',['B',cfg['vocab_size']]),('previous_logits',['B',cfg['vocab_size']]),
                ('digit_attention',['B',2]),(p,['B','H','T','T']),(ctx.input[0],['B','H','T','T'])]:
        g.output.append(V(n,TP.FLOAT,s))
    onnx.save(m,str(dst));return p,ctx.input[0]

def layout(rows):
    for r in rows:
        k=r['key_positions'][0];own,rv=r['source_token_positions']; assert max(own+rv)<k and max(rv)>max(own)
        excluded=set(own+rv+r['key_positions'])
        candidates=sorted((j for j in range(max(1,min(own)-5),k) if j not in excluded),
            key=lambda j:(min(abs(j-x) for x in rv),-j))
        assert len(candidates)>=len(rv)
        r['nearby_tokens']=sorted(candidates[:len(rv)])

class Run:
    def __init__(self,sess,cfg,taps):
        self.s,self.c,self.t=sess,cfg,taps; self.names={x.name for x in sess.get_inputs()}
        self.audit={'edge_masked_probability_max':0.0,'value_removed_weight_max':0.0,'identity_unselected_weight_max':0.0,
                    'attention_row_sum_error_max':0.0,'value_arm_nonmasked_weight_error':0.0,'seed_logits_max_error':0.0}
    def eval(self,inputs,rows,mode,want=False):
        B,T=len(inputs),max(map(len,inputs))
        i=np.arange(B);end=np.array([len(x)-1 for x in inputs]);K=np.array([x['key_positions'] for x in rows])
        ids=np.full((B,T),self.c['pad_token_id'],np.int64); mask=np.zeros_like(ids); pos=np.zeros_like(ids)
        for j,r in enumerate(inputs):
            ids[j,:len(r)]=r;mask[j,:len(r)]=1;pos[j,:len(r)]=np.arange(len(r))
        shape=B,self.c['num_attention_heads'],T,T
        edge=np.zeros(shape,bool);val=np.zeros(shape,bool)
        if mode!='clean':
            for j,r in enumerate(rows):
                cut=(r['nearby_tokens'] if mode=='nearby_edge' else r['source_token_positions'][1])
                arr=val if mode=='rival_value' else edge
                arr[j,3,K[j,0],cut]=True
        binx=np.broadcast_to(i[:,None],K.shape);h=np.full_like(K,2);e=np.broadcast_to(end[:,None],K.shape)
        feed=dict(input_ids=ids,attention_mask=mask,position_ids=pos,last_indices=np.column_stack([i,end]),
                  previous_indices=np.column_stack([i,end-1]),digit_indices=np.stack([binx,h,e,K],-1),
                  edge_mask=edge,value_mask=val)
        for n in self.names:
            if n.startswith('past_key_values.'):
                feed[n]=np.zeros((B,self.c['num_key_value_heads'],0,self.c['head_dim']),np.float32)
        outs=['logits','previous_logits','digit_attention',*self.t] if want else ['logits']
        z=self.s.run(outs,{k:v for k,v in feed.items() if k in self.names})
        if want:
            p,v=z[-2:]
            assert np.isfinite(p).all()
            assert np.count_nonzero(p[edge])==0 and np.count_nonzero(v[val])==0
            e1=float(np.max(np.abs(v[~val]-p[~val]),initial=0));assert e1==0
            rowsum=p.sum(axis=-1); err=float(np.max(np.abs(rowsum-1)*mask[:,None,:]));assert err<5e-6
            self.audit['attention_row_sum_error_max']=max(self.audit['attention_row_sum_error_max'],err)
            self.audit['value_arm_nonmasked_weight_error']=max(self.audit['value_arm_nonmasked_weight_error'],e1)
        return z

WORD_NUM={'4':4,'7':7,'four':4,'seven':7,'четири':4,'седем':7}
PAT=re.compile(r'^([47]|four|seven|четири|седем)\s+(days|дни)[.!]?$',re.I)
def greedy(run,cfg,tok,rows,first,second,mode,limit=10):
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
        pred=run.eval([starts[i]+gs[i] for i in live],[rows[i] for i in live],mode)[0].argmax(1)
        live=[i for i,t in zip(live,pred) if add(i,int(t)) and len(gs[i])<limit]
    return [tok.decode(g,skip_special_tokens=True) for g in gs]

def summarize(rows):
    table={}
    for l in ['en','bg']:
        table[l]={}
        rr=[r for r in rows if r['lang']==l]
        b={r['id']:r for r in rr if r['mode']=='clean'}
        for mode in MODES:
            z=[r for r in rr if r['mode']==mode]
            notes=sorted({r['note_id'] for r in z});assert len(notes)==32 and len(z)==64
            def paired(k,rows):
                return {n:all(r[k] for r in rows if r['note_id']==n) for n in notes}
            bef=paired('greedy_exact',b.values());aft=paired('greedy_exact',z)
            mm=lambda f:float(np.mean([r[f] for r in z]))
            dd=lambda f:float(np.mean([r[f]-b[r['id']][f] for r in z]))
            table[l][mode]=dict(n_notes=32,n_prompts=64,both_ranks=sum(paired('rank_win',z).values()),
               total_rank_wins=sum(r['rank_win'] for r in z),both_greedy_exact=sum(aft.values()),
               total_greedy_exact=sum(r['greedy_exact'] for r in z),correct_queries_by_requested_slot=[sum(r['greedy_exact'] and r['slot']==j for r in z) for j in (0,1)],
               notes_gained=sum(aft[n] and not bef[n] for n in notes),notes_lost=sum(bef[n] and not aft[n] for n in notes),
               number_distinct_valid_answers=sum(all(r['parsed_amount'] is not None for r in z if r['note_id']==n) and len({r['parsed_amount'] for r in z if r['note_id']==n})==2 for n in notes),
               attention_score_log_ratio_mean=mm('qk_score_ratio'),delta_attention_score_log_ratio=dd('qk_score_ratio'),
               final_margin_mean=mm('answer_logit_margin'),delta_final_margin=dd('answer_logit_margin'))
    return table

def write_csv(p,rows):
    with p.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def main(a):
    s=json.loads(a.inputs.read_text());R=[r for r in s if r['condition']=='C'];assert len(R)==128;layout(R)
    R.sort(key=lambda r:(r['lang'],len(r['ids']),r['id']))
    cfg=json.loads((a.assets/'config.json').read_text())
    tok=Tokenizer.from_file(str(a.assets/'tokenizer.json'))
    assert all(tok.id_to_token(r['ids'][-1])=='▁' for r in R)
    a.out.mkdir(parents=True,exist_ok=True)
    opt=ort.SessionOptions();opt.intra_op_num_threads=a.threads;opt.enable_mem_pattern=False;opt.enable_cpu_mem_arena=False
    graph_path=a.out/'temporary.onnx';out=[]
    try:
        taps=graph(a.assets/'model.onnx',graph_path,cfg);gc.collect()
        subj=ort.InferenceSession(str(graph_path),sess_options=opt,providers=['CPUExecutionProvider']);graph_path.unlink()
        run=Run(subj,cfg,taps)
        for mode in MODES:
            for start in range(0,len(R),a.batch):
                rr=R[start:start+a.batch]; p=[r['ids'] for r in rr]
                z,prev,att,prob,val=run.eval(p,rr,mode,True)
                first,second=prev.argmax(1),z.argmax(1)
                if start==0 or start+a.batch>=len(R):
                    check=run.eval([x[:-1] for x in p],rr,mode)[0]
                    e=float(np.max(np.abs(check-prev)));assert e<2e-4;np.testing.assert_array_equal(check.argmax(1),first)
                    run.audit['seed_logits_max_error']=max(run.audit['seed_logits_max_error'],e)
                text=greedy(run,cfg,tok,rr,first,second,mode)
                for j,(r,t) in enumerate(zip(rr,text)):
                    slot=r['target_slot'];other=1-slot; d1,d2=r['digit_ids'][slot],r['digit_ids'][other]
                    hit=PAT.fullmatch(t.strip().split('\n',1)[0].strip().casefold())
                    y=WORD_NUM[hit.group(1).lower()] if hit else None
                    out.append(dict(id=r['id'],note_id=r['note_id'],lang=r['lang'],template=r['template'],slot=slot,mode=mode,
                        target_digit=r['amounts'][slot],rival_digit=r['amounts'][other],rank_win=bool(att[j,slot]>att[j,other]),
                        qk_score_ratio=float(np.log(max(float(att[j,slot]),1e-40))-np.log(max(float(att[j,other]),1e-40))),
                        answer_logit_margin=float(z[j,d1]-z[j,d2]),conditional_top_digit_correct=bool(second[j]==d1),
                        greedy_exact=y==r['amounts'][slot],parsed_amount=y,full_greedy=t,
                        focal_owner_read_mass=float(prob[j,3,r['key_positions'][0],r['source_token_positions'][0]].sum()),
                        focal_rival_read_mass=float(prob[j,3,r['key_positions'][0],r['source_token_positions'][1]].sum()),
                        focal_rival_value_mass=float(val[j,3,r['key_positions'][0],r['source_token_positions'][1]].sum())))
                print(mode,start+len(rr),'/',len(R),flush=True)
            write_csv(a.out/'checkpoint.csv',out)
        if a.prior:
            with a.prior.open() as f: archive={r['id']:r for r in csv.DictReader(f) if r['condition']=='C'}
            original=[r for r in out if r['mode']=='clean']
            assert len(archive)==len(original)==128
            assert all(archive[r['id']]['generation']==r['full_greedy'] and (archive[r['id']]['exact_correct']=='True')==r['greedy_exact'] for r in original)
            run.audit['archived_clean_strings_exact']=len(original)
        if a.prior_rank:
            with a.prior_rank.open() as f: archive={r['id']:r for r in csv.DictReader(f) if r['condition']=='C'}
            assert len(archive)==128
            assert all((archive[r['id']]['target_rank_win']=='True')==r['rank_win'] for r in out if r['mode']=='clean')
            run.audit['archived_clean_rank_exact']=128
        write_csv(a.out/'per_prompt.csv',out)
        s=dict(summary=summarize(out),audit=run.audit,modes=list(MODES))
        (a.out/'summary.json').write_text(json.dumps(s,indent=2))
        print(json.dumps(s),flush=True)
    finally:graph_path.unlink(missing_ok=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('assets','inputs','out','prior','prior-rank'):p.add_argument('--'+n,type=Path,required=n in ('assets','inputs','out'))
    p.add_argument('--batch',type=int,default=32);p.add_argument('--threads',type=int,default=7)
    a=p.parse_args();main(a)
