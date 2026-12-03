"""Non-oracle attention gain sweeps, with exact unrestricted Gemma greedy decoding."""
import argparse,csv,gc,itertools,json,os,re
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as H,numpy_helper as NH,TensorProto as T
import onnxruntime as ort
from tokenizers import Tokenizer

def instrument(source,path):
    m=onnx.load(source);g=m.graph
    for layer,head in [(9,2),(12,1)]:
        opath=f'/model/layers.{layer}/self_attn/o_proj/MatMul'
        op=next(n for n in g.node if n.name==opath)
        parent=next(n for n in g.node if op.input[0] in n.output)
        before=next(n for n in g.node if parent.input[0] in n.output)
        assert parent.op_type=='Reshape' and before.op_type=='Transpose'
        assert [list(a.ints) for a in before.attribute if a.name=='perm']==[[0,2,1,3]]
        gain=f'gain_{layer}'
        g.input.append(H.make_tensor_value_info(gain,T.FLOAT,['B','T',4,1]))
        old=parent.input[0];parent.input[0]=f'target_gain_applied_{layer}'
        g.node.insert(next(i for i,n in enumerate(g.node) if n.name==parent.name),H.make_node('Mul',[old,gain],[parent.input[0]]))
    lm=g.node[-1];assert lm.name=='/lm_head/MatMul'
    g.initializer.append(NH.from_array(np.array(-1,np.int64),'final_query_index'))
    h=lm.input[0];lm.input[0]='gain_last_hidden'
    g.node.insert(len(g.node)-1,H.make_node('Gather',[h,'final_query_index'],[lm.input[0]],axis=1))
    v=next(x for x in g.output if x.name=='logits')
    v.type.tensor_type.shape.dim.pop(1)
    temp=path.with_suffix('.tmp.onnx')
    onnx.save(m,temp);temp.rename(path)

class Model:
    def __init__(self,path,threads):
        opt=ort.SessionOptions();opt.intra_op_num_threads=threads
        opt.enable_mem_pattern=False;opt.enable_cpu_mem_arena=False
        opt.log_severity_level=3
        self.s=ort.InferenceSession(str(path),sess_options=opt,providers=['CPUExecutionProvider'])
        self.past=[x.name for x in self.s.get_inputs() if x.name.startswith('past_key_values.')]
        self.present=['present.'+x.split('.',1)[1] for x in self.past]
        self.empty=np.zeros((1,1,0,256),np.float32)
    def step(self,ids,cache=None,arms=None,on=False):
        ids=np.asarray(ids,dtype=np.int64)
        B,T=ids.shape
        full=T if cache is None else T+cache[0].shape[2]
        gain9=np.ones((B,T,4,1),np.float32);gain12=gain9.copy()
        if on:
            aaa=np.asarray(arms,dtype=np.float32);assert aaa.shape==(B,2)
            gain9[:,-1,2,0]=aaa[:,0];gain12[:,-1,1,0]=aaa[:,1]
        f={'input_ids':ids,'attention_mask':np.ones((B,full),np.int64),'gain_9':gain9,'gain_12':gain12}
        f.update(zip(self.past,cache if cache is not None else [np.repeat(self.empty,B,0)]*len(self.past)))
        z,*rest=self.s.run(['logits',*self.present],f)
        assert z.shape==(B,262144)
        return z,rest

def argsort_top(z):return z.argmax(1)
def take(cache,i):return [a[i].copy() for a in cache]
def write(path,rows):
    with open(path,'w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

UNITS={
'day':('day','days','ден','дни'),
'hour':('hour','hours','час','часа','часове'),
'week':('week','weeks','седмица','седмици'),
'month':('month','months','месец','месеца','месеци'),
}
WORD={'4':4,'7':7,'four':4,'seven':7,'четири':4,'седем':7}
PAT=re.compile(r'^([47]|four|seven|четири|седем)\s+([a-zа-я]+)[.!]?$',re.I)
def parse(s):
    hit=PAT.fullmatch(s.strip().split('\n',1)[0].strip().casefold())
    if not hit:return None,None
    unit=next((k for k,variants in UNITS.items() if hit[2] in variants),None)
    return WORD[hit[1]],unit

def batches(rows,n):
    groups=defaultdict(list)
    for r in rows:groups[len(r['ids'])].append(r)
    for k,x in sorted(groups.items()):
        for i in range(0,len(x),n):yield x[i:i+n]

def run_batch(model,tok,rows,arms,arm_batch,limit,audit,variant):
    # The detected raw prompt is colon-terminated; whitespace is never forced for generation.
    ids=np.array([r['ids'] for r in rows],np.int64)
    B,T=ids.shape
    if any(tok.id_to_token(int(v))!='▁' for v in ids[:,-1]):raise ValueError('missing archival diagnostic space')
    for r in rows:
        assert r.get('raw_prompt_ids',r['ids'][:-1])==r['ids'][:-1]
    z,cache=model.step(ids[:,:-1])
    first=argsort_top(z)
    # Check that incremental caching and gains agree with full no-cache evaluation.
    for ia in range(0,len(arms),arm_batch):
        aa=arms[ia:ia+arm_batch]
        ii=np.tile(np.arange(B),len(aa));gains=np.repeat(aa,B,axis=0)
        spaces=ids[ii,-1]
        W=len(ii)
        z,K=model.step(spaces[:,None],take(cache,ii),gains,on=True)
        for j,h in enumerate(aa):
            key=j*B
            audit_key=f'{rows[0]["lang"]}:{float(h[0])}/{float(h[1])}'
            if audit_key in audit.setdefault('audited_lang_arms',[]):continue
            audit['audited_lang_arms'].append(audit_key)
            z0,_=model.step(ids[:min(B,2)],arms=np.tile(h,(min(B,2),1)),on=True)
            zcache=z[key:key+min(B,2)]
            refs=z0[:,[236812,236832]]
            err=float(np.max(np.abs(refs-zcache[:,[236812,236832]])))
            audit['space_cache_logit_max_abs_difference']=max(audit['space_cache_logit_max_abs_difference'],err)
            if err>3e-4 or not np.array_equal(z0.argmax(1),zcache.argmax(1)):
                raise AssertionError(('cache vs full',err,variant,h,z0.argmax(1),zcache.argmax(1)))
        top=argsort_top(z)
        done=[False]*W
        eos={1}
        gs=[[] for _ in ii]
        def append(j,t):
            if t in eos:return False
            gs[j].append(int(t))
            return len(gs[j])<limit and '\n' not in tok.decode(gs[j],skip_special_tokens=True).lstrip('\n')
        # Prefix tracks exist for both paths. Most prompts naturally select the standalone space.
        live=[]; alternate=[]
        for j,i in enumerate(ii):
            f=int(first[i])
            if not append(j,f):done[j]=True;continue
            if f==int(spaces[j]):
                if append(j,int(top[j])):live.append(j)
            else:alternate.append(j)
        def advance(active,states):
            while active:
                last=np.array([[gs[j][-1]] for j in active])
                z1,new=model.step(last,states)
                nx=[]; keep=[]
                for u,(j,t) in enumerate(zip(active,z1.argmax(1))):
                    if append(j,int(t)):nx.append(j);keep.append(u)
                if not nx:break
                active=nx;states=take(new,keep)
        advance(live,take(K,live) if live else None)
        advance(alternate,take(cache,ii[alternate]) if alternate else None)
        for j,i in enumerate(ii):
            r=rows[i];slot=r['target_slot'];d=r['digit_ids'];want=r['amounts'][slot]
            gen=tok.decode(gs[j],skip_special_tokens=True)
            amount,unit=parse(gen)
            yield dict(id=r['id'],note_id=r['note_id'],lang=r['lang'],condition=r['condition'],cohort=r.get('cohort','single'),frame=r.get('template',r.get('frame','')),target_slot=slot,
                       l9h2=float(gains[j,0]),l12h1=float(gains[j,1]),expected=want,expected_unit=r.get('unit','day'),parsed_amount=amount,parsed_unit=unit,greedy_exact=amount==want and unit==r.get('unit','day'),raw_output=gen,
                       tokens=json.dumps(gs[j]),native_space=int(first[i])==int(spaces[j]),forced_space_margin=float(z[j,d[slot]]-z[j,d[1-slot]]),
                       forced_space_top_correct=int(top[j])==d[slot],greedy_first_token=int(first[i]))

def main(a):
    rows=json.loads(a.inputs.read_text())
    if a.cohort:rows=[r for r in rows if r.get('cohort') in a.cohort]
    if a.limit:rows=rows[:a.limit]
    a.out.mkdir(parents=True,exist_ok=True)
    if a.build or not a.graph.exists():
        instrument(a.assets/'model.onnx',a.graph);gc.collect()
    tok=Tokenizer.from_file(str(a.assets/'tokenizer.json'))
    assert tok.id_to_token(236812)=='4' and tok.id_to_token(236832)=='7'
    model=Model(a.graph,a.threads)
    arms=list(itertools.product(a.l9,a.l12))
    diag={'setting':'true greedy from unchanged raw prompt; intervention only at naturally produced standalone answer space','space_cache_logit_max_abs_difference':0.0}
    out=[];seen=0
    for batch in batches(rows,a.batch):
        out.extend(run_batch(model,tok,batch,arms,a.arm_batch,a.max_tokens,diag,'primary'))
        seen+=len(batch);print('scored prompts',seen,'/',len(rows),flush=True)
        write(a.out/'per_prompt.csv',out)
    diag['inputs']=len(rows);diag['arms']=arms
    (a.out/'audit.json').write_text(json.dumps(diag,indent=2)); print(json.dumps(diag))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,default=Path('layer-assets'));p.add_argument('--graph',type=Path,default=Path('query-steering/gemma_gain.onnx'));p.add_argument('--inputs',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--build',action='store_true');p.add_argument('--batch',type=int,default=24);p.add_argument('--arm-batch',type=int,default=3);p.add_argument('--threads',type=int,default=4);p.add_argument('--limit',type=int);p.add_argument('--max-tokens',type=int,default=10);p.add_argument('--cohort',nargs='+')
    p.add_argument('--l9',type=float,nargs='+',default=[1,1.5,2,3]);p.add_argument('--l12',type=float,nargs='+',default=[1,.5,0]);main(p.parse_args())
