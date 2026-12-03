"""One Gemma forward pass per variant, exposing all post-MLP branch outputs."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
from safetensors.numpy import load_file
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer

from collect import make_feed
from collect_edits import encoding, suffix_index

SYMPTOM = {
    'case-01': ('преди две седмици', 'two weeks earlier'),
    'case-03': ('От два месеца', 'for two months'),
    'case-08': ('преди пет дни', 'five days earlier'),
    'case-13': ('преди 10 дни', '10 days ago'),
    'case-17': ('от десет дни', 'for ten days'),
}


def create_graph(src, dst, width, n_layers):
    model = onnx.load(str(src))
    hooks = []
    for layer in range(n_layers):
        prefix = f'/model/layers.{layer}/'
        members = [x for x in model.graph.node if x.name.startswith(prefix)]
        if not members:
            raise ValueError(f'No layer nodes under {prefix}')
        add = members[-1]
        branch = add.input[1] if len(add.input) > 1 else ''
        if add.op_type != 'Add' or not branch.startswith(prefix+'post_feedforward_layernorm/'):
            raise ValueError(f'Unexpected boundary at {layer}: {add.name}, {list(add.input)}')
        hooks.append(branch)
    needed = set(hooks)
    for i in range(len(model.graph.node)-1,-1,-1):
        node=model.graph.node[i]
        if needed.intersection(node.output):
            needed.update(x for x in node.input if x)
        else:
            del model.graph.node[i]
    for attr in ('initializer','input'):
        seq=getattr(model.graph,attr)
        for i in range(len(seq)-1,-1,-1):
            if seq[i].name not in needed:
                del seq[i]
    del model.graph.output[:]
    del model.graph.value_info[:]
    for hook in hooks:
        model.graph.output.append(helper.make_tensor_value_info(hook,TensorProto.FLOAT,['batch','tokens',width]))
    onnx.save(model,str(dst))
    return hooks


def prep(rows,tokenizer,cfg):
    samples, align = [], []
    base = 0
    for r in rows:
        a,b=r['start'],r['end']
        text = r['text']
        neg = text[:a-1]+text[b:]
        assert text[a-1]==' ' and neg == r['edited_text'] and text[a:b] == r['duration_phrase']
        p,n=encoding(tokenizer,text,cfg),encoding(tokenizer,neg,cfg)
        pk,nk=suffix_index(p[0],p[1],text,b),suffix_index(n[0],n[1],neg,a-1)
        matched=[(pk[k],nk[k]) for k in sorted(pk.keys()&nk.keys())]
        assert len(matched)>=4
        pp=[i for i,(l,h) in enumerate(p[1]) if h>l and h<=a-1 and i<len(n[0]) and p[0][i]==n[0][i] and p[1][i]==n[1][i]]
        assert pp
        indices=lambda offsets,l,h: [i for i,(u,v) in enumerate(offsets) if u<h and v>l]
        dur=indices(p[1],a,b)
        assert dur
        sym=[[],[]]
        if r['case_id'] in SYMPTOM:
            phrase=SYMPTOM[r['case_id']][r['lang']=='en']
            for i,(v,e) in enumerate(((text,p),(neg,n))):
                k=v.rindex(phrase)
                sym[i]=indices(e[1],k,k+len(phrase))
                assert sym[i]
        for v,(e,string) in enumerate(((p,text),(n,neg))):
            samples.append({'case_id':r['case_id'],'lang':r['lang'],'variant':'full' if v==0 else 'deleted',
                            'tokens':e[0],'offsets':e[1],'pieces':e[2],'text':string,'base':base})
            base+=len(e[0])
        align.append({'duration':dur,'prefix':pp,'suffix':matched[:4],'last':matched[-1],
                      'symptom_full':sym[0],'symptom_deleted':sym[1]})
    return samples,align


def run_backend(path,samples,cfg,threads):
    n_layers=cfg['num_hidden_layers']; width=cfg['hidden_size']
    raw=[np.empty((sum(len(x['tokens']) for x in samples),width),np.float32) for _ in range(n_layers)]
    options=ort.SessionOptions()
    options.intra_op_num_threads=threads
    with tempfile.TemporaryDirectory(prefix='gemma-scope-mlp-') as tmp:
        graph=Path(tmp)/'mlp_outputs.onnx'
        print('Creating all-layer MLP-output graph',flush=True)
        hooks=create_graph(path,graph,width,n_layers)
        sess=ort.InferenceSession(str(graph),sess_options=options,providers=['CPUExecutionProvider'])
        graph.unlink()
        for start in range(0,len(samples),8):
            batch=samples[start:start+8]
            length=max(len(s['tokens']) for s in batch)
            inp=np.full((len(batch),length),cfg['pad_token_id'],np.int64)
            mask=np.zeros_like(inp)
            for i,s in enumerate(batch):
                end=len(s['tokens'])
                inp[i,:end]=s['tokens']
                mask[i,:end]=1
                if 'masked_keys' in s:
                    mask[i,s['masked_keys']]=0
            outs=sess.run(hooks,make_feed(sess,inp,mask,cfg))
            for layer,x in enumerate(outs):
                assert x.shape==(len(batch),length,width) and np.isfinite(x).all()
                for i,s in enumerate(batch):
                    raw[layer][s['base']:s['base']+len(s['tokens'])]=x[i,:len(s['tokens'])]
            print(f'Gemma forward: {start + len(batch)}/{len(samples)} inputs',flush=True)
    return raw,hooks


def encode_sae(w,x):
    acts=np.empty((len(x),len(w['b_enc'])),np.float32)
    for i in range(0,len(x),256):
        pre=x[i:i+256]@w['w_enc']+w['b_enc']
        acts[i:i+256]=np.where(pre>w['threshold'],np.maximum(pre,0),0)
    return acts


def summaries(acts, samples, align, rows):
    fields='phrase_mean phrase_max suffix_pos suffix_neg last_pos last_neg symptom_max_pos symptom_max_neg'.split()
    out={k:[] for k in fields}
    max_prefix_error=0.; flips=0
    miss=np.full(acts.shape[1],np.nan,np.float32)
    for i,m in enumerate(align):
        p,n=samples[i*2:i*2+2]
        xp=acts[p['base']:p['base']+len(p['tokens'])]
        xn=acts[n['base']:n['base']+len(n['tokens'])]
        d=xp[m['duration']]
        pairs=np.array(m['suffix'])
        f,z=m['symptom_full'],m['symptom_deleted']
        vals=[d.mean(0),d.max(0),xp[pairs[:,0]].mean(0),xn[pairs[:,1]].mean(0),
              xp[m['last'][0]],xn[m['last'][1]],xp[f].max(0) if f else miss,xn[z].max(0) if z else miss]
        for k,v in zip(fields,vals):
            out[k].append(v)
        pp,nn=xp[m['prefix']],xn[m['prefix']]
        max_prefix_error=max(max_prefix_error,float(np.max(np.abs(pp-nn))))
        flips+=int(np.sum((pp!=0)!=(nn!=0)))
    return {k:np.stack(v) for k,v in out.items()},max_prefix_error,flips


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,default=Path('assets'))
    parser.add_argument('--data',type=Path,default=Path('cases.jsonl'))
    parser.add_argument('--out',type=Path,default=Path('acts'))
    parser.add_argument('--threads',type=int,default=6)
    parser.add_argument('--position-control',action='store_true',help='Mask duration keys while preserving original positions; run in a separate output directory')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    cfg=json.loads((args.assets/'config.json').read_text())
    rows=[json.loads(s) for s in args.data.read_text(encoding='utf-8').splitlines() if s]
    tok=Tokenizer.from_file(str(args.assets/'tokenizer.json'))
    samples,align=prep(rows,tok,cfg)
    if args.position_control:
        base=0
        for i,m in enumerate(align):
            pos=samples[2*i]
            neg=dict(pos,variant='masked',masked_keys=m['duration'])
            # All positions and unmasked IDs are now identical in each pair.
            for token in m['duration']:
                u,v=pos['offsets'][token]
                r=rows[i]
                assert u>=r['start']-1 and v<=r['end'], (r['case_id'], u, v)
            for x in (pos,neg):
                x['base']=base
                base+=len(x['tokens'])
            samples[2*i+1]=neg
            m['suffix']=[(p,p) for p,_ in m['suffix']]
            m['last']=(m['last'][0],m['last'][0])
            m['symptom_deleted']=m['symptom_full']
    ids=[r['case_id'] for r in rows]; langs=[r['lang'] for r in rows]
    for filename,records in [('token_metadata',samples),('regions',align)]:
        (args.out/(filename+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf-8')
    raw,hooks=run_backend(args.assets/'model.onnx',samples,cfg,args.threads)
    diag=[]
    with threadpool_limits(limits=args.threads):
        for layer,x in enumerate(raw):
            sae_path=args.assets/'mlp'/f'{layer:02d}'
            sae=json.loads((sae_path/'config.json').read_text())
            assert sae['hf_hook_point_in']==f'model.layers.{layer}.post_feedforward_layernorm.output'
            w=load_file(sae_path/'params.safetensors')
            assert w['w_enc'].shape==(cfg['hidden_size'],16384)
            acts=encode_sae(w,x)
            summary,eps,flips=summaries(acts,samples,align,rows)
            ids_index,ft_index=np.nonzero(acts)
            before=x[::7]
            recon=acts[::7]@w['w_dec']+w['b_dec']
            err=float(np.square(before-recon).sum()/np.square(before-w['b_dec']).sum())
            new={'layer':layer,'hook':hooks[layer],'published_l0':sae.get('l0'),
                 'observed_l0':len(ids_index)/len(acts),'sampled_reconstruction_error_ratio_to_decoder_bias':err,
                 'prefix_max_abs_sae_difference':eps,'prefix_active_state_flips':flips}
            diag.append(new)
            fname=args.out/f'layer_{layer:02d}.npz'
            np.savez_compressed(fname,ids=ids,langs=langs,**summary)
            if not args.position_control:
                np.savez_compressed(args.out/f'token_sae_{layer:02d}.npz',token_index=ids_index.astype(np.int32),
                                    feature_index=ft_index.astype(np.int16),activation=acts[ids_index,ft_index])
            print(new,flush=True)
            del acts,w
    (args.out/'diagnostics.json').write_text(json.dumps(diag,indent=2)+'\n')

if __name__=='__main__':
    main()
