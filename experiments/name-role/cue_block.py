"""Test whether a rival-name head's visible clause reads drive the later A transfer."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from sweep import Native,make_cases,span_offsets,load,write,WR,MR,MH

def parse(s):
    l,block,head,transfer=s.split(':');return (l,int(block),int(head),int(transfer))

@torch.inference_mode()
def run(a,model,tok,cases):
    out=[]
    for lang,block,head,transfer in a.candidate:
        assert block<transfer<=WR
        cs=[(k,v) for k,v in cases.items() if k[0]==lang and (not a.holdout or k[1]%2==1)]
        rec,od,dd=map(list,zip(*[v for k,v in cs]))
        full=Native(model,[r['ids'] for r in rec]);x=full.cache(MR)
        Q=full.QK(x[MR],MR)[0][:,MH,-1].float()
        an=Native(model,[r['ids'][:r['key_positions'][0]+1] for r in rec]);ast=an.cache(WR)
        name=an.loc([r['source_token_positions'][0] for r in rec]);target=an.loc([r['key_positions'][0] for r in rec])
        a17,w0=an.writer(ast[WR],target)
        base=an.score_m19(Q,a17,target)
        dn=Native(model,[r['ids'][:r['key_positions'][0]+1] for r in dd]);dst=dn.cache(transfer)
        rname=dn.loc([r['source_token_positions'][1] for r in dd]); rcue=[span_offsets(tok,r) for r in dd]
        def following(z):
            v=ast[transfer].clone();v[an.ii[:,None],name]=z[dn.ii[:,None],rname]
            _,wp=an.writer(an.tail(v,transfer,WR),target)
            return an.score_m19(Q,(a17.float()+(wp-w0)).to(a17.dtype),target)-base
        clean=following(dst[transfer])
        for kind in ('all_cues','relation','cessation','clause_verb','nearby'):
            edit=[];nn=[];words=[]
            for j,r in enumerate(dd):
                src=[];term=[]
                cat=('relation','cessation','clause_verb','status') if kind in ('all_cues','nearby') else (kind,)
                earliest=min(r['source_token_positions'][1])
                for c in cat:
                    for w,k in rcue[j][c]:
                        eligible=[t for t in k if t<earliest]
                        if eligible:src.extend(eligible);term.append(w)
                # Same number of nearby competing source keys; don't mask names or annotated cue fragments.
                src=sorted(set(src));nn.append(len(src))
                if kind=='nearby' and src:
                    gold=set(src)
                    occupied={u for q in r['source_token_positions'] for u in q}
                    occupied|={u for values in rcue[j].values() for _, ix in values for u in ix}
                    start=max(2,min(r['source_token_positions'][0])-15)
                    legal=set(range(start,earliest))-occupied
                    selected=sorted(legal,key=lambda k:(min(abs(k-t) for t in gold),-k))[:len(src)]
                    if len(selected)<len(src):
                        nn[-1]=0;src=[]
                    else:src=selected;term=[tok.id_to_token(r['ids'][k]) for k in src]
                words.append(term)
                if a.broadcast and src:
                    # Stop each candidate word's outgoing edges to *any* later token
                    # through the name, so earlier relay tokens cannot carry this cue.
                    for q in range(min(src)+1, max(r['source_token_positions'][1])+1):
                        eligible=[x+dn.off[j] for x in src if x<q]
                        if eligible:edit.append((j,head,q+dn.off[j],eligible))
                else:
                    for q in rname[j].tolist():edit.append((j,head,q,[x+dn.off[j] for x in src]))
            if head==-1:
                z=dst[block]
                tiled=[(j,h,q,src) for j,_,q,src in edit for h in range(4)]
                for bl in range(block,transfer):z=dn.step(z,bl,edge=tiled)
            else:
                xblk=dn.step(dst[block],block,edge=edit)
                z=dn.tail(xblk,block+1,transfer)
            post=following(z)
            for j,r in enumerate(rec):
                out.append(dict(lang=lang,a_id=r['id'],donor_id=dd[j]['id'],frame=r['template'],block=block,head=head,transfer_layer=transfer,cue_block=kind,n_visible=nn[j],terms=';'.join(words[j]),
                                baseline_rival_transfer=float(clean[j]),post_rival_transfer=float(post[j]),cue_block_shift=float(post[j]-clean[j])))
        print('cue block',lang,block,head,'export',transfer,flush=True)
    write(a.out/'cue_block.csv',out)
    gg=defaultdict(list)
    for r in out:gg[r['lang'],r['block'],r['head'],r['transfer_layer'],r['cue_block']].append(r)
    rr=[]
    for (l,b,h,t,c),z in sorted(gg.items()):
        valid=[x for x in z if x['n_visible']]
        rr.append(dict(lang=l,block=b,head=h,transfer=t,category=c,n=len(z),n_visible=len(valid),
                       clean_rival=np.mean([q['baseline_rival_transfer'] for q in z]),post_rival=np.mean([q['post_rival_transfer'] for q in z]),
                       mean_with_visible=float(np.mean([q['cue_block_shift'] for q in valid])) if valid else 0.,
                       mean_all=float(np.mean([q['cue_block_shift'] for q in z])),
                       shifts_by_frame=';'.join(f"{i}:{np.mean([q['cue_block_shift'] for q in z if q['frame']==i]):+.4f}" for i in sorted({r['frame'] for r in z}))))
    write(a.out/'cue_block_summary.csv',rr)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--assets',type=Path,default=Path('scale-binding/assets'));p.add_argument('--inputs',type=Path,default=Path('binding-shortcuts/data/inputs.json'));p.add_argument('--out',type=Path,required=True)
    p.add_argument('--candidate',type=parse,action='append',required=True);p.add_argument('--threads',type=int,default=4);p.add_argument('--holdout',action='store_true');p.add_argument('--broadcast',action='store_true');a=p.parse_args()
    model,tok=load(a.assets,a.threads,'bfloat16');a.out.mkdir(parents=True,exist_ok=True)
    run(a,model,tok,make_cases(a.inputs,tok))
