"""Gemma query-swap attribution at every aligned head-output/token, with exact holdout checks."""
import argparse, copy, csv, json, os, re
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import Gemma3ForCausalLM, DynamicCache

def inputs(path,tok,allowed):
    gs=defaultdict(list)
    for r in json.loads(path.read_text()):
        key=(r['cohort'],r['lang'],r['condition'],r['family'],str(r['shot']))
        if key in allowed: gs[key+(r['note_id'],)].append(r)
    result=[]; excluded=[]
    for key,rs in sorted(gs.items()):
        rs.sort(key=lambda r:r['target_slot'])
        assert len(rs)==2 and [r['target_slot'] for r in rs]==[0,1] and rs[0]['note']==rs[1]['note'] and rs[0]['amount']!=rs[1]['amount']
        ids=[]; roles=[]
        for r in rs:
            p=r['prompt']; start=p.rfind(r['drug']); assert start>p.rfind(r['note'])+len(r['note'])-1
            enc=tok.encode(p,add_special_tokens=False)
            edit_end=start+len(r['drug'])
            rl=['query_name' if a<edit_end and b>start else 'post_query' if a>=edit_end else 'prefix' for a,b in enc.offsets]
            seq=enc.ids
            if seq[0]!=2: seq=[2]+seq; rl=['prefix']+rl
            ids.append(seq+[tok.token_to_id('▁')]); roles.append(rl+['answer_space'])
        if len(ids[0])!=len(ids[1]):
            excluded.append({'stratum':key[:-1],'note_id':key[-1],'lengths':list(map(len,ids))}); continue
        first=next(i for i,(a,b) in enumerate(zip(*ids)) if a!=b)
        last=max(i for i,(a,b) in enumerate(zip(*ids)) if a!=b)
        if not all(any(rl[i]=='query_name' for rl in roles) for i in range(first,last+1) if ids[0][i]!=ids[1][i]):
            raise ValueError(f'not a query-only token swap: {key}')
        for i,r in enumerate(rs):
            result.append(dict(r,group=':'.join(key[:-1]),clean=ids[i],corr=ids[1-i],first=first,roles=roles[i],
                               holdout=int(r['template'])%2==1,target=tok.token_to_id(str(r['amount'])),rival=tok.token_to_id(str(rs[1-i]['amount']))))
    if not result: raise ValueError('No aligned reciprocal pairs in eligible strata')
    assert all(r['target'] is not None and r['rival'] is not None for r in result)
    return result,excluded

class Runner:
    def __init__(self,a):
        self.model=Gemma3ForCausalLM.from_pretrained(a.assets,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False)
        self.cfg=self.model.config
        self.layers=self.model.model.layers
        self.width=self.cfg.head_dim;self.heads=self.cfg.num_attention_heads
    def prefix(self,clean,corr,mask,rows):
        cut=min(clean.shape[1]-len(r['clean'])+r['first'] for r in rows)
        assert torch.equal(clean[:,:cut],corr[:,:cut])
        with torch.no_grad():
            past=self.model.model(input_ids=clean[:,:cut],attention_mask=mask[:,:cut],
               position_ids=(mask[:,:cut].cumsum(-1)-1).clamp(min=0),use_cache=True,
               past_key_values=DynamicCache(config=self.cfg)).past_key_values
        return cut,past
    def run(self,ids,mask,tg,rv,grad=False,capture=False,patch=None,prefix=None):
        vals={}; hh=[]
        def make(l):
            def hook(mod,args):
                x=args[0]
                if patch is not None and l==patch[0]:
                    _,h,coords,donor=patch
                    x=x.clone(); b,p=coords
                    x[b,p,h*self.width:(h+1)*self.width]=donor[b,p,h*self.width:(h+1)*self.width]
                if capture:
                    if grad: x.retain_grad()
                    vals[l]=x
                return (x,*args[1:])
            return hook
        for l,lay in enumerate(self.layers):
            if capture or (patch is not None and l==patch[0]):
                hh.append(lay.self_attn.o_proj.register_forward_pre_hook(make(l)))
        try:
            with torch.set_grad_enabled(grad):
                cut,past=prefix if prefix is not None else (0,None)
                emb=self.model.model.embed_tokens(ids[:,cut:]).detach().requires_grad_(grad)
                pos=(mask.cumsum(-1)-1).clamp(min=0)[:,cut:]
                final=self.model.model(inputs_embeds=emb,attention_mask=mask,position_ids=pos,
                   use_cache=(past is not None),past_key_values=copy.deepcopy(past) if past is not None else None).last_hidden_state[:,-1:]
                # Shared LM projection reproduced as a two-column GEMV-style forward.
                # Output is cast to FP32 only after BF16 rounding.
                W=self.model.lm_head.weight
                scores=(final.float()*torch.stack((W[tg],W[rv]),dim=1).float()).sum(-1).to(final.dtype).float()
                if self.cfg.final_logit_softcapping:
                    cap=self.cfg.final_logit_softcapping
                    scores=(scores/cap).tanh()*cap
                margins=scores[:,0]-scores[:,1]
                if grad: margins.sum().backward()
            return margins.detach(), vals
        finally:
            for h in hh: h.remove()
    def verify_projection(self,clean,mask,tg,rv,margins):
        with torch.no_grad():
            native=self.model(input_ids=clean,attention_mask=mask,position_ids=(mask.cumsum(-1)-1).clamp(min=0),use_cache=False,logits_to_keep=1).logits[:,-1].float()
        b=torch.arange(len(clean))
        err=(native[b,tg]-native[b,rv]-margins).abs().max().item()
        assert err<=.16,err
        return err

def load_batch(rows):
    n=max(len(r['clean']) for r in rows)
    def seq(k): return torch.tensor([[0]*(n-len(r[k]))+r[k] for r in rows])
    return seq('clean'),seq('corr'),torch.tensor([[0]*(n-len(r['clean']))+[1]*len(r['clean']) for r in rows]),torch.tensor([r['target'] for r in rows]),torch.tensor([r['rival'] for r in rows])

def batches(rows,n):
    groups=defaultdict(list)
    for r in rows: groups[r['group'],len(r['clean'])//32].append(r)
    for v in groups.values():
        for i in range(0,len(v),n): yield v[i:i+n]

def write(path,rows):
    if not rows:return
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    tok=Tokenizer.from_file(str(a.assets/'tokenizer.json'))
    allowed={tuple(k.split(':')) for k in a.allow}
    rows,excluded=inputs(a.inputs,tok,allowed)
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    (out/'input_audit.json').write_text(json.dumps({'arms':len(rows),'groups':sorted({r['group'] for r in rows}),'excluded':excluded},indent=2))
    if a.preflight: return
    if not a.gate_done or not a.gate_done.is_file(): raise SystemExit('Behavior gate marker required before loading checkpoint.')
    run=Runner(a)
    codes=[]; margin_rows=[]; atlas=[]; verified={}; prefix_max=0.; batch_n=0
    for bb in batches(rows,a.batch):
        clean,corr,mask,tg,rv=load_batch(bb)
        pref=run.prefix(clean,corr,mask,bb) if a.prefix_cache else None
        cut=pref[0] if pref is not None else 0
        cm,c=run.run(clean,mask,tg,rv,capture=True,prefix=pref)
        rm,r=run.run(corr,mask,tg,rv,grad=True,capture=True,prefix=pref)
        if bb[0]['group'] not in verified:
            verified[bb[0]['group']]=max(run.verify_projection(clean,mask,tg,rv,cm),run.verify_projection(corr,mask,tg,rv,rm))
        score=[]; peak=[]
        for l in range(len(run.layers)):
            dw=c[l].float()-r[l].detach().float()
            g=r[l].grad
            assert g is not None
            score.append((dw*g.float()).view(dw.shape[0],dw.shape[1],run.heads,run.width).sum(-1).numpy())
            peak.append(dw.abs().amax(-1).numpy())
        s=np.pad(np.stack(score,axis=1),((0,0),(0,0),(cut,0),(0,0))); peaks=np.pad(np.stack(peak,axis=1),((0,0),(0,0),(cut,0)))
        for i,b in enumerate(bb):
            ni=len(b['clean']); off=clean.shape[1]-ni
            p=float(np.max(peaks[i,:,off:off+b['first']]))
            prefix_max=max(prefix_max,p)
            assert p==0.,p
            x=s[i,:,off:,:].transpose(0,2,1)
            role=np.asarray(b['roles'])
            codes.append(np.stack([x[...,role==k].sum(-1) for k in ('query_name','post_query','answer_space')]+[x.sum(-1)],axis=-1))
            atlas.append(x)
            margin_rows.append({k:b[k] for k in ('id','note_id','group','template','holdout','target_slot')} | {'clean_margin':float(cm[i]),'corrupt_margin':float(rm[i]),'desired_change':float(cm[i]-rm[i]),'tokens':ni})
        batch_n+=len(bb)
        print('attribution',batch_n,'/',len(rows),flush=True)
    mat=np.stack(codes)
    max_t=max(x.shape[-1] for x in atlas)
    all_pos=np.full(mat.shape[:3]+(max_t,),np.nan,dtype=np.float32)
    for i,x in enumerate(atlas):all_pos[i,...,-x.shape[-1]:]=x
    np.savez_compressed(out/'attribution.npz',scores=mat,answer_aligned_signed=all_pos,ids=np.array([r['id'] for r in margin_rows]),roles=np.array(['query_name','post_query','answer_space','all']))
    write(out/'margins.csv',margin_rows)
    rank=[]; selected={}
    for group in sorted({r['group'] for r in margin_rows}):
        dis=np.array([r['group']==group and not r['holdout'] for r in margin_rows])
        val=np.array([r['group']==group and r['holdout'] for r in margin_rows])
        if not dis.any() or not val.any(): continue
        for j,k in enumerate(['query_name','post_query','answer_space','all']):
            d=mat[dis,...,j]; v=mat[val,...,j]
            mean=d.mean(0); absmean=np.abs(d).mean(0)
            ar=(-absmean.ravel()).argsort(); sr=(-mean.ravel()).argsort()
            for order,flat in enumerate(sr):
                l,h=np.unravel_index(flat,mean.shape)
                rank.append(dict(group=group,role=k,layer=int(l),head=int(h),rank_signed=order+1,rank_abs=int(np.flatnonzero(ar==flat)[0]+1),
                                 discovery_n=len(d),holdout_n=len(v),discovery_signed=float(mean[l,h]),discovery_abs=float(absmean[l,h]),
                                 holdout_signed=float(v[:,l,h].mean()),holdout_abs=float(np.abs(v[:,l,h]).mean())))
            if k!='all':
                selected.setdefault(group,[]).extend((k,*map(int,np.unravel_index(flat,mean.shape))) for flat in sr[:a.exact_top])
    write(out/'ranks.csv',rank)
    (out/'attribution_audit.json').write_text(json.dumps(dict(prefix_delta_max=prefix_max,candidate_margin_native_max_abs=verified,heads=run.heads,layers=len(run.layers),
         cached_identical_prefix=a.prefix_cache, split='discovery even frames; held-out odd frames',criterion='conditioned next 4/7 margin, explicit standalone space; not full-generation accuracy'),indent=2))
    if not a.exact_top:return
    valid=[r for r in rows if r['holdout'] and r['group'] in selected]; exact=[]; done=0; identity=0.; replay_dev=0.
    ref={r['id']:r for r in margin_rows}
    for bb in batches(valid,a.batch):
        clean,corr,mask,tg,rv=load_batch(bb)
        pref=run.prefix(clean,corr,mask,bb) if a.prefix_cache else None
        cut=pref[0] if pref is not None else 0
        cm,c=run.run(clean,mask,tg,rv,capture=True,prefix=pref)
        rm,r=run.run(corr,mask,tg,rv,capture=True,prefix=pref)
        replay_dev=max(replay_dev,max(abs(ref[b['id']]['corrupt_margin']-float(rm[i])) for i,b in enumerate(bb)))
        for k,l,h in selected[bb[0]['group']]:
            coords=[(i,clean.shape[1]-len(b['clean'])+j-cut) for i,b in enumerate(bb) for j,v in enumerate(b['roles']) if v==k and clean.shape[1]-len(b['clean'])+j>=cut]
            if not coords: continue
            ij=tuple(map(torch.tensor,zip(*coords)))
            pm,_=run.run(corr,mask,tg,rv,patch=(l,h,ij,c[l]),prefix=pref)
            im,_=run.run(corr,mask,tg,rv,patch=(l,h,ij,r[l]),prefix=pref)
            identity=max(identity,float((im-rm).abs().max()))
            for i,b in enumerate(bb):
                exact.append({k:b[k] for k in ('id','note_id','group','template','target_slot')} | dict(role=k,layer=l,head=h,
                      clean=float(cm[i]),corrupt=float(rm[i]),patched=float(pm[i]),restoration=float(pm[i]-rm[i]),
                      upward_flip=bool(rm[i]<=0 and pm[i]>0),downward_flip=bool(rm[i]>0 and pm[i]<=0)))
        done+=len(bb);print('exact',done,'/',len(valid),flush=True)
    assert identity==0.,identity
    write(out/'exact.csv',exact)
    ex=defaultdict(list)
    for v in exact: ex[v['group'],v['role'],v['layer'],v['head']].append(v)
    write(out/'exact_summary.csv',[dict(group=g,role=k,layer=l,head=h,n=len(v),mean_shift=float(np.mean([x['restoration'] for x in v])),
         up=sum(x['upward_flip'] for x in v),down=sum(x['downward_flip'] for x in v))
         for (g,k,l,h),v in ex.items()])
    (out/'exact_audit.json').write_text(json.dumps(dict(identity_max=identity,exact_unpatched_vs_eap_variation_max=replay_dev),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,default=Path('scale-binding/assets'))
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--allow',action='append',required=True,help='cohort:lang:condition:family:shot (repeat)')
    p.add_argument('--threads',type=int,default=6);p.add_argument('--batch',type=int,default=6)
    p.add_argument('--prefix-cache',action='store_true');p.add_argument('--exact-top',type=int,default=1);p.add_argument('--gate-done',type=Path);p.add_argument('--preflight',action='store_true')
    main(p.parse_args())
