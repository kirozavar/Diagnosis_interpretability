"""Center the answer-space L9H2 output over literal note medication names."""
import argparse,csv,gc,json,re,sys
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as H,numpy_helper as NH,TensorProto as T
import onnxruntime as ort
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'query-steering'))
from run import Model as Parent,take,parse,write
LEXICON={
'en':('aspirin','metformin','heparin','famotidine','magnesium citrate','dimenhydrinate','saline','glucose','lactated Ringer’s solution','budesonide','ferrous sulfate','folic acid','enalapril','simvastatin','bisoprolol'),
'bg':('аспирин','метформин','хепарин','фамотидин','магнезиев цитрат','дименхидринат','физиологичен разтвор','глюкоза','разтвор на Рингер с лактат','будезонид','железен сулфат','фолиева киселина','еналаприл','симвастатин','бисопролол')
}
TAG={'en':('Note: ','\nMedicine: '),'bg':('Извлечение: ','\nЛекарство: ')}
def variants(text,lang):
    note, query=TAG[lang]
    prefix,after=text.rsplit(query,1)
    current,tail=after.split('\n',1)
    only_note=prefix.rsplit('\n'+note,1)[1]
    matches={w.casefold():w for w in LEXICON[lang] if re.search(r'(?<!\w)'+re.escape(w)+r'(?!\w)',only_note,re.I)}
    # Preserve the actual query's capitalization. Counterfactuals use the fixed dictionary surfaces.
    assert current.casefold() in matches,(current,only_note)
    matches[current.casefold()]=current
    return current, {k:prefix+query+w+'\n'+tail for k,w in sorted(matches.items())}
def encode(t,tok,space):
    ids=tok.encode(t.rstrip(' ')+' ',add_special_tokens=False).ids
    if ids[0]!=2:ids=[2]+ids
    assert ids[-1]==space
    return tuple(ids)

def instrument(src,path):
    m=onnx.load(src); g=m.graph
    lm=g.node[-1];assert lm.name=='/lm_head/MatMul'
    insert=lambda n,x:g.node.insert(next(i for i,t in enumerate(g.node) if n.name==t.name),x)
    def const(n,x):g.initializer.append(NH.from_array(np.asarray(x),n));return n
    end=const('center_final_query',np.array(-1,np.int64))
    cols=const('center_head_columns',np.arange(512,768,dtype=np.int64))
    op=next(n for n in g.node if n.name=='/model/layers.9/self_attn/o_proj/MatMul')
    old=op.input[0];op.input[0]='centered_head_flat'
    g.input.append(H.make_tensor_value_info('center_delta',T.FLOAT,['B','T',1024]))
    insert(op,H.make_node('Add',[old,'center_delta'],[op.input[0]]))
    # Tap pre- and post-patch vectors for explicit isolation and cache checks.
    for source,tag in [(old,'original'),(op.input[0],'patched')]:
        g.node.append(H.make_node('Gather',[source,end],['last_flat_'+tag],axis=1))
        g.node.append(H.make_node('Gather',['last_flat_'+tag,cols],['head_'+tag],axis=1))
        g.output.append(H.make_tensor_value_info('head_'+tag,T.FLOAT,['B',256]))
    h=lm.input[0];lm.input[0]='center_last_hidden'
    insert(lm,H.make_node('Gather',[h,end],[lm.input[0]],axis=1))
    v=next(x for x in g.output if x.name=='logits');v.type.tensor_type.shape.dim.pop(1)
    temp=path.with_suffix('.tmp.onnx');onnx.save(m,temp);temp.rename(path)

class Model(Parent):
    def get(self,ids,cache=None,delta=None,out='greedy'):
        ids=np.asarray(ids,dtype=np.int64);B,T=ids.shape
        full=T if cache is None else T+cache[0].shape[2]
        x=np.zeros((B,T,1024),np.float32)
        if delta is not None:
            np.testing.assert_equal(delta.shape,(B,256));x[:,-1,512:768]=delta
        f={'input_ids':ids,'attention_mask':np.ones((B,full),np.int64),'center_delta':x}
        f.update(zip(self.past,cache if cache is not None else [np.repeat(self.empty,B,0)]*len(self.past)))
        if out=='head':
            r=ort.RunOptions();r.only_execute_path_to_fetches=True
            return self.s.run(['head_original'],f,r)[0]
        if out=='audit':return self.s.run(['logits','head_original','head_patched'],f)
        if out=='greedy':
            z,*rest=self.s.run(['logits',*self.present],f);return z,rest
        if out=='patched':
            z,h,h1,*rest=self.s.run(['logits','head_original','head_patched',*self.present],f);return z,h,h1,rest
        raise ValueError(out)

def doc_variants(rows,tok,audit):
    all_ids={};params=[]
    for r in rows:
        lang=r['lang']; text=r.get('text') or r['prompt']
        current,surface=variants(text,lang)
        seq={k:encode(v,tok,r['ids'][-1]) for k,v in surface.items()}
        real=seq[current.casefold()]
        assert real==tuple(r['ids']),(r['id'],real,r['ids'])
        # Audits only. Neither mentions nor target labels feed the lexical extraction or gain.
        if 'mentions' in r: assert set(seq)=={m['drug'].casefold() for m in r['mentions']}
        else: assert len(seq)==1
        same_length=all(len(s)==len(real) for s in seq.values())
        assert same_length,(r['id'],{k:len(v) for k,v in seq.items()})
        all_ids.update({v:None for v in seq.values()})
        params.append((current.casefold(),seq))
    audit['n_distinct_query_runs']=len(all_ids)
    audit['n_equal_length_prompt_families']=len(rows)
    return params,all_ids

def pack_groups(rows,b):
    g=defaultdict(list)
    for r in rows:g[len(r)].append(r)
    for n,z in sorted(g.items()):
        for i in range(0,len(z),b):yield z[i:i+b]

def calibrate(model,rows,params,all_ids,batch,audit,out):
    ct=0
    for keys in pack_groups(all_ids,batch):
        h=model.get(keys,out='head')
        for k,r in zip(keys,h):all_ids[k]=r.copy()
        ct+=len(keys)
        if ct%96<batch:print('calibrated',ct,'/',len(all_ids),flush=True)
    by_note={};raw=[];z=[]
    for r,(actual,seq) in zip(rows,params):
        names=list(seq)
        h=np.stack([all_ids[seq[k]] for k in names])
        avg=h.astype(np.float64).mean(0)
        c=(h-avg).astype(np.float32)
        cz=float(np.max(np.abs(c.astype(np.float64).mean(0))))
        audit['max_centered_mean_abs']=max(audit['max_centered_mean_abs'],cz)
        assert cz<1e-6
        k=names.index(actual);v=h[k]; d=c[k]
        family=(r.get('cohort','single'),r['note_id'])
        sig=tuple((u,seq[u]) for u in names)
        if family in by_note and audit.get("kind")!="uniform head scaling control":assert by_note[family]==sig
        by_note[family]=sig
        if len(h)==1: assert (d==0).all()
        if len(h)==2:
            err=np.max(np.abs(v-d*2-h[1-k]));assert err<2e-6,err
            audit['max_two_name_negative_one_transplant_error']=max(audit['max_two_name_negative_one_transplant_error'],float(err))
        z.append((r,v if audit.get("kind")=="uniform head scaling control" else d,v))
        raw.append(dict(id=r['id'],cohort=r.get('cohort','single'),note_id=r['note_id'],lang=r['lang'],condition=r['condition'],
                        actual=actual,names=json.dumps(names,ensure_ascii=False),n_names=len(names),current_norm=float(np.linalg.norm(v)),
                        mean_norm=float(np.linalg.norm(avg)),centered_norm=float(np.linalg.norm(d)),centered_fraction=float(np.linalg.norm(d)/np.linalg.norm(v))))
    write(out/'calibration.csv',raw)
    return z

def run_batch(model,tok,z,gains,arm_batch,limit,audit):
    rows,delta,h_base=zip(*z);delta=np.stack(delta);h_base=np.stack(h_base)
    ids=np.array([r['ids'] for r in rows],np.int64);B,T=ids.shape
    x,cache=model.get(ids[:,:-1])
    first=x.argmax(1)
    for a0 in range(0,len(gains),arm_batch):
        aa=gains[a0:a0+arm_batch]
        ii=np.tile(np.arange(B),len(aa));g=np.repeat(aa,B);dd=delta[ii]*np.asarray(g[:,None]-1.,dtype=np.float32)
        spaces=ids[ii,-1]
        z,h,h1,K=model.get(spaces[:,None],take(cache,ii),dd,'patched')
        e=float(np.max(np.abs(h-h_base[ii])));audit['max_cached_head_error']=max(audit['max_cached_head_error'],e)
        assert e<1e-4,e
        np.testing.assert_array_equal(h+dd,h1)
        lang=rows[0]['lang']
        for k,gain in enumerate(aa):
            key=f'{lang}:{gain}'
            if key in audit['audited_full_runs']:continue
            audit['audited_full_runs'].append(key)
            zz,h0,h2=model.get(ids[:1],delta=dd[k*B:k*B+1],out='audit')
            e=float(np.max(np.abs(zz[0,[236812,236832]]-z[k*B,[236812,236832]])))
            audit['max_cached_logit_error']=max(audit['max_cached_logit_error'],e)
            assert e<3e-4 and zz.argmax(1)[0]==z[k*B].argmax(0),e
        top=z.argmax(1);W=len(ii);gs=[[] for _ in ii]
        def append(j,t):
            if t==1:return False
            gs[j].append(int(t))
            return len(gs[j])<limit and '\n' not in tok.decode(gs[j],skip_special_tokens=True).lstrip('\n')
        live=[]; alternate=[]
        for j,i in enumerate(ii):
            f=int(first[i])
            if not append(j,f):continue
            if f==int(spaces[j]):
                if append(j,int(top[j])):live.append(j)
            else:alternate.append(j)
        def advance(active,states):
            while active:
                last=np.array([[gs[j][-1]] for j in active])
                z1,new=model.get(last,states); nx=[]; keep=[]
                for u,(j,t) in enumerate(zip(active,z1.argmax(1))):
                    if append(j,int(t)):nx.append(j);keep.append(u)
                if not nx:break
                active=nx;states=take(new,keep)
        advance(live,take(K,live) if live else None)
        advance(alternate,take(cache,ii[alternate]) if alternate else None)
        for j,i in enumerate(ii):
            r=rows[i];slot=r['target_slot'];d=r['digit_ids'];want=r['amounts'][slot]
            gen=tok.decode(gs[j],skip_special_tokens=True); amount,unit=parse(gen)
            yield dict(id=r['id'],note_id=r['note_id'],lang=r['lang'],condition=r['condition'],cohort=r.get('cohort','single'),frame=r.get('template',''),target_slot=slot,
                       l9h2=float(g[j]),l12h1=1.,expected=want,expected_unit=r.get('unit','day'),parsed_amount=amount,parsed_unit=unit,greedy_exact=amount==want and unit==r.get('unit','day'),raw_output=gen,
                       tokens=json.dumps(gs[j]),native_space=int(first[i])==int(spaces[j]),forced_space_margin=float(z[j,d[slot]]-z[j,d[1-slot]]),
                       forced_space_top_correct=int(top[j])==d[slot],greedy_first_token=int(first[i]))
def main(a):
    rows=sum([json.loads(p.read_text()) for p in a.inputs],[])
    if a.limit:rows=rows[:a.limit]
    a.out.mkdir(parents=True,exist_ok=True)
    tok=Tokenizer.from_file(str(a.assets/'tokenizer.json'))
    diag={k:0. for k in ('max_centered_mean_abs','max_two_name_negative_one_transplant_error','max_cached_head_error','max_cached_logit_error')}
    diag['audited_full_runs']=[]
    params,all_ids=doc_variants(rows,tok,diag)
    if a.uniform:
        params=[(k,{k:v[k]}) for k,v in params]
        all_ids={next(iter(v.values())):None for _,v in params}
        diag['n_distinct_query_runs']=len(all_ids)
        diag['kind']='uniform head scaling control'
    if a.build or not a.graph.exists():instrument(a.assets/'model.onnx',a.graph);gc.collect()
    model=Model(a.graph,a.threads)
    calibrated=calibrate(model,rows,params,all_ids,a.batch,diag,a.out)
    groups=defaultdict(list)
    for triple in calibrated:groups[(triple[0]['lang'],len(triple[0]['ids']))].append(triple)
    result=[];done=0
    for _,group in sorted(groups.items(),key=lambda kv:(-sum(d[0]['condition']=='C' for d in kv[1])/len(kv[1]),kv[0])):
        for j in range(0,len(group),a.batch):
            b=group[j:j+a.batch]
            result.extend(run_batch(model,tok,b,a.gains,a.arm_batch,a.max_tokens,diag))
            done+=len(b);print('greedy',done,'/',len(rows),flush=True)
        write(a.out/'per_prompt.csv',result)
    diag['n_prompts']=len(rows);diag['gains']=a.gains
    diag['native_space_count']=sum(r['native_space'] and r['l9h2']==1. for r in result)
    (a.out/'audit.json').write_text(json.dumps(diag,indent=2));print(json.dumps(diag))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,default=Path('layer-assets'));p.add_argument('--graph',type=Path,default=Path('query-centered/gemma_center.onnx'));p.add_argument('--inputs',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--build',action='store_true');p.add_argument('--batch',type=int,default=24);p.add_argument('--arm-batch',type=int,default=3);p.add_argument('--threads',type=int,default=6);p.add_argument('--limit',type=int);p.add_argument('--max-tokens',type=int,default=10)
    p.add_argument('--uniform',action='store_true');p.add_argument('--gains',type=float,nargs='+',default=[1,1.5,2,3,5,8]);main(p.parse_args())
