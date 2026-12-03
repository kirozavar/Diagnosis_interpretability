"""Equivalent 270M same-owner EN↔BG write cosine on the matched 1B prompts."""
import argparse,csv,gc,hashlib,json
from collections import defaultdict
from pathlib import Path
import numpy as np

def build(cfg,source,dest):
    import onnx
    from onnx import helper as H,numpy_helper
    m=onnx.load(str(source),load_external_data=False)
    g=m.graph; dic={z.name:z for z in g.node}
    att='/model/layers.10/self_attn/'
    soft=dic[att+'Softmax'].output[0]
    op=dic[att+'o_proj/MatMul']
    w=next(u for u in g.initializer if u.name==op.input[1])
    W=numpy_helper.to_array(w).copy()
    mat=[dic[att+'MatMul_1']]
    assert len(mat)==1 and soft in dic[att+'Where_3'].input and mat[0].input[0]==dic[att+'Where_3'].output[0]
    soft=mat[0].input[0]
    val=mat[0].input[1]
    shapes={soft:['B',4,'S','S'],val:['B',4,'S',256],op.input[0]:['B','S',1024]}
    pending=set(shapes);kept=[]
    for z in reversed(g.node):
        if pending.intersection(z.output):
            pending.difference_update(z.output)
            pending.update(t for t in z.input if t)
            kept.append(z.name)
    keep=set(kept)
    for i in range(len(g.node)-1,-1,-1):
        if g.node[i].name not in keep: del g.node[i]
    for name in ('initializer','input'):
        seq=getattr(g,name)
        for i in range(len(seq)-1,-1,-1):
            if seq[i].name not in pending: del seq[i]
    del g.output[:]
    for x,s in shapes.items(): g.output.append(H.make_tensor_value_info(x,onnx.TensorProto.FLOAT,s))
    onnx.save(m,str(dest))
    np.save(dest.with_suffix('.wo.npy'),W[3*256:4*256])
    j=dest.with_suffix('.json')
    j.write_text(json.dumps({'tensors':list(shapes),'initializer':w.name},indent=2))

def calc(a,cfg):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(a.tok))
    assert hashlib.sha256(a.tok.read_bytes()).digest()==hashlib.sha256(a.scaletok.read_bytes()).digest()
    choices={(int(r['frame']),int(r['order']),int(r['digit_order'])):r for r in csv.DictReader(a.comparison.open()) if int(r['slot'])==0}
    assert len(choices)==16
    meta={r['id']:r for r in json.loads(a.original.read_text())};rows=[]
    for r in json.loads(a.inputs.read_text()):
        if not (r['cohort']=='original' and r['condition']=='C' and r['family']=='clause' and r['shot']==0 and r['target_slot']==0): continue
        key=(r['template'],r['order'],r['digit_order'])
        if key not in choices:continue
        old=meta[r['source_id']]
        ids=tok.encode(r['prompt']+' ',add_special_tokens=False).ids
        if ids[0]!=cfg['bos_token_id']:ids=[cfg['bos_token_id']]+ids
        off=len(ids)-len(old['ids']); d=old['key_positions'][0]+off
        assert ids[-1]==tok.token_to_id('▁') and ids[-(len(old['ids'])-int(min(old['key_positions']))+3):]==old['ids'][-(len(old['ids'])-int(min(old['key_positions']))+3):]
        assert ids[d]==tok.token_to_id(str(r['amounts'][0]))
        names=[[p+off for p in ind] for ind in old['source_token_positions']]
        assert all(max(v)<d for v in names)
        rows.append((key,r['lang'],ids,d,names))
    assert len(rows)==len(choices)*2
    opt=ort.SessionOptions();opt.intra_op_num_threads=a.threads;opt.inter_op_num_threads=1
    opt.enable_cpu_mem_arena=False;opt.enable_mem_pattern=False;opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess=ort.InferenceSession(str(a.graph),sess_options=opt,providers=['CPUExecutionProvider'])
    tensors=json.loads(a.graph.with_suffix('.json').read_text())['tensors']
    W=np.load(a.graph.with_suffix('.wo.npy'))
    reads={}; worst=0.
    for i in range(0,len(rows),a.batch):
        group=rows[i:i+a.batch];B=len(group);T=max(len(x[2]) for x in group)
        ids=np.zeros((B,T),dtype=np.int64);mask=np.zeros_like(ids);pos=np.zeros_like(ids)
        for j,(_,_,v,_,_) in enumerate(group):
            ids[j,:len(v)]=v;mask[j,:len(v)]=1;pos[j,:len(v)]=np.arange(len(v))
        f=dict(input_ids=ids,position_ids=pos,attention_mask=mask)
        valid={o.name for o in sess.get_inputs()}
        for n in valid:
            if n.startswith('past_key_values.'): f[n]=np.zeros((B,cfg['num_key_value_heads'],0,256),dtype=np.float32)
        probs,value,mix=sess.run(tensors,{k:v for k,v in f.items() if k in valid})
        assert probs.shape==(B,4,T,T) and value.shape==(B,4,T,256)
        for j,(key,lang,_,digit,names) in enumerate(group):
            p=probs[j,3,digit];v=value[j,3]
            err=float(np.max(np.abs(p@v-mix[j,digit,3*256:4*256])))
            worst=max(worst,err)
            reads[key,lang]=[(float(p[n].sum()),(p[n]@v[n])@W) for n in names]
        print('capture 270M',i+B,'/',len(rows),flush=True)
    assert worst<1e-4,worst
    def cos(x,y):
        den=np.linalg.norm(x)*np.linalg.norm(y)
        return float(x@y/den) if den>1e-12 else None
    data=[]
    for k,b in sorted(choices.items()):
        en,bg=(reads[k,l] for l in ('en','bg'))
        data.append(dict(frame=k[0],order=k[1],digit_order=k[2],cos_270m_owner_cross=cos(en[0][1],bg[0][1]),
                         cos_1b_owner_cross=float(b['owner_cross_cos']),cos_270m_rival_cross=cos(en[1][1],bg[1][1]),cos_1b_rival_cross=float(b['rival_cross_cos']),
                         cos_270m_en_owner_rival=cos(en[0][1],en[1][1]),cos_270m_bg_owner_rival=cos(bg[0][1],bg[1][1]),
                         en_270m_owner_mass=en[0][0],bg_270m_owner_mass=bg[0][0],en_1b_owner_mass=float(b['en_owner_mass']),bg_1b_owner_mass=float(b['bg_owner_mass'])))
    with a.out.with_suffix('.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    nums={key:float(np.mean([r[key] for r in data if r[key] is not None])) for key in data[0] if key.startswith(('cos','en_','bg_'))}
    nums['n_unique_en_bg_notes']=len(data);nums['native_mixture_max_abs_error']=worst
    nums['caveat']='Matched original, clause C, zero shot, first written digit; descriptive cross-model comparison of native-writer pre-post-RMS projected terms, not causal evidence for multilinguality or effect of size alone.'
    a.out.with_suffix('.json').write_text(json.dumps(nums,indent=2)); print(json.dumps(nums,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['build','run'])
    p.add_argument('--config',type=Path,default=Path('layer-assets/config.json'))
    p.add_argument('--model',type=Path,default=Path('layer-assets/model.onnx'))
    p.add_argument('--tok',type=Path,default=Path('layer-assets/tokenizer.json'))
    p.add_argument('--scaletok',type=Path,default=Path('scale-binding/assets/tokenizer.json'))
    p.add_argument('--graph',type=Path,default=Path('name-role/checks/L10_read.onnx'))
    p.add_argument('--inputs',type=Path,default=Path('scale-binding/data/inputs.json'))
    p.add_argument('--original',type=Path,default=Path('binding-shortcuts/data/inputs.json'))
    p.add_argument('--comparison',type=Path,default=Path('scale-binding/mech/roles/cross/owner_gap_and_write.csv'))
    p.add_argument('--out',type=Path,default=Path('name-role/checks/overlap270_summary'))
    p.add_argument('--threads',type=int,default=2);p.add_argument('--batch',type=int,default=4);a=p.parse_args()
    cfg=json.loads(a.config.read_text())
    if a.stage=='build':build(cfg,a.model,a.graph)
    else:calc(a,cfg)
