"""Audit SAE reconstruction by language and token region, excluding BOS separately."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from safetensors.numpy import load_file
from threadpoolctl import threadpool_limits

from collect_mlp import run_backend

def calc_group(keep, err, bias, firing):
    return {'n':int(keep.sum()),'mean_l0':float(firing[keep].mean()),
            'error_ratio_sum':float(err[keep].sum()/max(float(bias[keep].sum()),1e-12)),
            'error_ratio_median':float(np.median(err[keep]/np.maximum(bias[keep],1e-12))),
            'fraction_better_than_bias_only':float((err[keep]<bias[keep]).mean())}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,default=Path('assets'))
    parser.add_argument('--acts',type=Path,default=Path('acts'))
    parser.add_argument('--out',type=Path,default=Path('results/reconstruction_audit.json'))
    args=parser.parse_args()
    cfg=json.loads((args.assets/'config.json').read_text())
    samples=[json.loads(l) for l in (args.acts/'token_metadata.jsonl').read_text().splitlines()]
    regions=[json.loads(l) for l in (args.acts/'regions.jsonl').read_text().splitlines()]
    raw,_=run_backend(args.assets/'model.onnx',samples,cfg,6)
    bos=np.zeros(len(raw[0]),bool)
    span=bos.copy(); suffix=bos.copy(); last=bos.copy(); bg=bos.copy(); full=bos.copy(); symptom=bos.copy()
    for i,(p,n) in enumerate(zip(samples[::2],samples[1::2])):
        for j,s in enumerate((p,n)):
            base=s['base']
            bos[base]=True
            bg[base:base+len(s['tokens'])]=s['lang']=='bg'
            full[base:base+len(s['tokens'])]=j==0
            suffix[base+np.array(regions[i]['suffix'])[:,j]]=True
            last[base+regions[i]['last'][j]]=True
            loc=regions[i]['symptom_full' if j==0 else 'symptom_deleted']
            if loc:
                symptom[base+np.array(loc)]=True
        span[p['base']+np.array(regions[i]['duration'])]=True
    groups={'all':np.ones_like(bos),'bos':bos,'non_bos':~bos,'non_bos_bg':~bos&bg,'non_bos_en':~bos&~bg,
            'duration_tokens':span,'near_suffix':suffix,'last_token':last,'symptom_duration':symptom}
    out=[]
    with threadpool_limits(6):
        for layer,x in enumerate(raw):
            with np.load(args.acts/f'token_sae_{layer:02d}.npz',allow_pickle=False) as dat:
                arr=coo_matrix((dat['activation'],(dat['token_index'],dat['feature_index'])),shape=(len(x),16384)).tocsr()
            w=load_file(args.assets/f'mlp/{layer:02d}/params.safetensors')
            rec=arr@w['w_dec']+w['b_dec']
            err=np.square(x-rec).sum(-1)
            bias=np.square(x-w['b_dec']).sum(-1)
            firing=np.diff(arr.indptr)
            row={'layer':layer,**{key:calc_group(mask,err,bias,firing) for key,mask in groups.items()},
                 'top_error_tokens':[int(i) for i in np.argsort(err)[-5:][::-1]]}
            out.append(row)
            print(layer,'non-BOS',row['non_bos'],'suffix error',round(row['near_suffix']['error_ratio_sum'],5),flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
    main()
