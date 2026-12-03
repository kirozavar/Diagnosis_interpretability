"""Gemma3 1B native BF16 reciprocal single-drug copy route tests."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import Gemma3ForCausalLM
from transformers.models.gemma3.modeling_gemma3 import create_causal_mask, create_sliding_window_causal_mask, apply_rotary_pos_emb


def write(path,a):
    temp=path.with_suffix(path.suffix+'.tmp')
    if path.suffix=='.csv':
        with temp.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=a[0]);w.writeheader();w.writerows(a)
    else:
        temp.write_text(json.dumps(a,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temp.replace(path)


def load_rows(path,tok,bos=2):
    rows=[r for r in json.loads(path.read_text(encoding='utf-8')) if r['shot']==0]
    assert len(rows)==48
    grouped=defaultdict(list)
    for r in rows:
        prompt=r['prompt']
        assert prompt.endswith(':')
        amount=r['expected_amount']
        expected=' '+r['expected_surface']
        raw=[bos,*tok.encode(prompt,add_special_tokens=False).ids]
        appended=[bos,*tok.encode(prompt+expected,add_special_tokens=False).ids]
        assert appended[:len(raw)]==raw
        source=tok.token_to_id(str(amount))
        surrounding=appended[len(raw):]
        assert surrounding[:2]==[tok.token_to_id('▁'),source],(r['id'],surrounding)
        r.update(raw_ids=raw,ids=[*raw,surrounding[0]],candidate=source,other=tok.token_to_id(str(11-amount)))
        grouped[r['lang'],r['template']].append(r)
    for (lang,frame),pair in grouped.items():
        assert sorted(p['expected_amount'] for p in pair)==[4,7]
        u,v=(p['ids'] for p in pair)
        dif=[i for i,(a,b) in enumerate(zip(u,v)) if a!=b]
        assert len(u)==len(v) and len(dif)==1
        for r in pair:
            r['source_digit']=dif[0]
            assert r['ids'][dif[0]]==r['candidate'] and r['ids'][dif[0]-1]==tok.token_to_id('▁')
            assert r['ids'][-1]==tok.token_to_id('▁')
    assert len(grouped)==24
    return rows,grouped


def make_mask(batch,length,real,edges,prototype,heads):
    """Expand the existing mask; only selected answer-query -> source-key edges change."""
    if prototype is None:
        i=torch.arange(length)
        allowed=(i[None,:]<=i[:,None])[None,None].expand(batch,1,-1,-1)&real[:,None,None,:].bool()
    else:
        assert prototype.ndim==4 and prototype.shape[-2:]==(length,length),(prototype.shape,length)
        allowed=prototype
    z=allowed.expand(batch,heads,length,length).clone()
    for h,q,k in edges:
        assert torch.all(q>k) and torch.all(real[torch.arange(batch),q]) and torch.all(real[torch.arange(batch),k])
        current=z[torch.arange(batch),h,q,k]
        if z.dtype==torch.bool:
            assert current.all()
            z[torch.arange(batch),h,q,k]=False
        else:
            assert torch.isfinite(current).all() and (current==0).all()
            z[torch.arange(batch),h,q,k]=float('-inf')
    return z


class Session:
    @torch.inference_mode()
    def __init__(self,model,rows,quick_checks=False):
        self.model=model
        self.core=model.model
        self.rows=rows
        self.n=len(rows)
        self.L=len(self.core.layers)
        self.H=model.config.num_attention_heads
        self.D=model.config.head_dim
        self.idx=torch.arange(self.n)
        self.reverse=self.idx^1
        self.length=max(len(r['ids']) for r in rows)
        self.ids=torch.zeros(self.n,self.length,dtype=torch.long)
        self.mask=torch.zeros_like(self.ids)
        src=[]
        for i,r in enumerate(rows):
            x=torch.tensor(r['ids'])
            self.ids[i,-len(x):]=x
            self.mask[i,-len(x):]=1
            src.append(self.length-len(x)+r['source_digit'])
        self.positions=(self.mask.cumsum(-1)-1).clamp(min=0)
        self.source=torch.tensor(src,dtype=torch.long)
        self.answer=torch.full((self.n,),self.length-1,dtype=torch.long)
        self.digits=torch.tensor([[r['candidate'],r['other']] for r in rows])
        self.base=self.model(input_ids=self.ids,attention_mask=self.mask,position_ids=self.positions,
                             use_cache=False,output_hidden_states=True,logits_to_keep=1)
        self.states=self.base.hidden_states
        assert len(self.states)==self.L+1
        self.logits=self.base.logits[:,0].float()
        self.base_margin=self.margin(self.logits)
        self.ideal=self.margin(self.logits[self.reverse])
        self.cache_pos=torch.arange(self.length)
        inp=dict(config=self.model.config,input_embeds=self.states[0],attention_mask=self.mask,
                 cache_position=self.cache_pos,past_key_values=None,position_ids=self.positions)
        self.masks=dict(full_attention=create_causal_mask(**inp),sliding_attention=create_sliding_window_causal_mask(**inp))
        self.rope_g=self.core.rotary_emb(self.states[0],self.positions)
        self.rope_l=self.core.rotary_emb_local(self.states[0],self.positions)
        self.audit={'native_tail_full_max_abs_diff':0.,'restricted_lm_head_max_abs_diff':0.,
                    'hard_mask_zero_probability_verified':0,'explicit_no_edge_mask_max_abs_diff':0.}
        # Probe both ends of native suffix replay; prefix residual tensors come from same actual model.
        for l in ((self.L-1,) if quick_checks else (0,self.L//2,self.L-1)):
            t=self.tail(l,full=True)
            err=(t-self.logits).abs().max().item()
            self.audit['native_tail_full_max_abs_diff']=max(self.audit['native_tail_full_max_abs_diff'],err)
            assert err==0,(l,err)
        v=self.tail(self.L-1,full=False)
        self.audit['restricted_lm_head_max_abs_diff']=(v-self.logits[self.idx[:,None],self.digits]).abs().max().item()
        assert self.audit['restricted_lm_head_max_abs_diff']<=.0625,self.audit

    def margin(self,z):
        x=z[self.idx[:,None],self.digits] if z.shape[1]!=2 else z
        return x[:,0]-x[:,1]

    def edge_audit(self,l,h,q,k,x,mask):
        att=self.core.layers[l].self_attn
        hs=self.core.layers[l].input_layernorm(x)
        shape=(*hs.shape[:-1],-1,self.D)
        qr=att.q_norm(att.q_proj(hs).view(shape).transpose(1,2))
        kr=att.k_norm(att.k_proj(hs).view(shape).transpose(1,2))
        rope=self.rope_l if att.is_sliding else self.rope_g
        qr,kr=apply_rotary_pos_emb(qr,kr,*rope)
        qv=qr[self.idx,h,q].float()
        kv=kr[:,h//att.num_key_value_groups].float()
        scores=torch.einsum('bd,bkd->bk',qv,kv)*att.scaling
        selected=mask[self.idx,h,q]
        if mask.dtype==torch.bool:
            scores=scores.masked_fill(~selected,float('-inf'))
        else:
            scores=scores+selected.float()
        p=scores.softmax(-1)
        assert torch.isfinite(p).all() and not p[self.idx,k].any()
        self.audit['hard_mask_zero_probability_verified']+=len(k)

    @torch.inference_mode()
    def tail(self,start,patched=None,full=False,edges=None,audit_edges=False,only_mask=None):
        x=self.states[start] if patched is None else patched
        for l in range(start,self.L):
            layer=self.core.layers[l]
            mask=self.masks[layer.attention_type]
            if (edges and l in edges) or l==only_mask:
                es=edges.get(l,[]) if edges else []
                mask=make_mask(self.n,self.length,self.mask,es,mask,self.H)
                if audit_edges:
                    for h,q,k in es:
                        self.edge_audit(l,h,q,k,x,mask)
            x=layer(x,position_embeddings_global=self.rope_g,position_embeddings_local=self.rope_l,
                    attention_mask=mask,position_ids=self.positions,past_key_values=None,
                    use_cache=False,cache_position=self.cache_pos)[0]
        x=self.core.norm(x[:,-1,:])
        if full:
            return self.model.lm_head(x).float()
        chosen=self.model.lm_head.weight[self.digits].float()
        return torch.einsum('bd,bkd->bk',x.float(),chosen).to(x.dtype).float()

    @torch.inference_mode()
    def residual(self,l,role):
        p=self.source if role=='digit' else self.answer
        base=self.states[l]
        w=base.clone()
        w[self.idx,p]=base[self.reverse,p]
        return self.tail(l,w)

    @torch.inference_mode()
    def capture_heads(self,l):
        result={}
        def capture(_,args):
            result['x']=args[0][self.idx,self.answer].clone()
        hook=self.core.layers[l].self_attn.o_proj.register_forward_pre_hook(capture)
        try:
            self.tail(l)
        finally:
            hook.remove()
        return result['x']

    @torch.inference_mode()
    def heads(self,choices,reads,full=True,self_patch=False):
        handles=[]
        try:
            for l,hs in choices.items():
                def make(l1,hs1):
                    def replace(_,args):
                        x=args[0].clone()
                        for h in hs1:
                            d=slice(h*self.D,(h+1)*self.D)
                            donor=self.idx if self_patch else self.reverse
                            x[self.idx,self.answer,d]=reads[l1][donor,d]
                        return (x,*args[1:])
                    return replace
                handles.append(self.core.layers[l].self_attn.o_proj.register_forward_pre_hook(make(l,hs)))
            return self.tail(min(choices),full=full)
        finally:
            for h in handles:
                h.remove()

    @torch.inference_mode()
    def block(self,choices,nearby=False):
        lo=min(choices)
        probe=self.tail(lo,full=True,only_mask=lo)
        error=(probe-self.logits).abs().max().item()
        # Explicit masked SDPA selects a slightly different kernel than an implicit causal mask; check relevant identity.
        assert torch.equal(probe.argmax(-1),self.logits.argmax(-1)) and (self.margin(probe)-self.base_margin).abs().max().item()<=.0625,(lo,error)
        self.audit['explicit_no_edge_mask_max_abs_diff']=max(self.audit['explicit_no_edge_mask_max_abs_diff'],error)
        edges={l:[(h,self.answer,self.source-(1 if nearby else 0)) for h in hs] for l,hs in choices.items()}
        return self.tail(lo,full=True,edges=edges,audit_edges=True)


def summarize(S,tag,z,extra):
    before=S.base_margin
    post=S.margin(z)
    ms=before-post
    recovery=ms/(before-S.ideal)
    rows=[]
    for i,r in enumerate(S.rows):
        rows.append(dict(lang=r['lang'],id=r['id'],template=r['template'],target=r['expected_amount'],tag=tag,**extra,
                         clean_margin=float(before[i]),post_margin=float(post[i]),donor_or_block_shift=float(ms[i]),
                         fraction_of_donor_swap=float(recovery[i]),restricted_rival_preferred=bool(post[i]<0),
                         full_vocab_donor_wins=bool(z.shape[1]!=2 and int(z[i].argmax())==r['other']),
                         full_vocab_target_wins=bool(z.shape[1]!=2 and int(z[i].argmax())==r['candidate'])))
    return rows


def groupstats(rows,keys):
    out=[]
    for key in sorted({tuple(r[k] for k in keys) for r in rows}):
        rr=[r for r in rows if tuple(r[k] for k in keys)==key]
        out.append(dict(**dict(zip(keys,key)),n=len(rr),mean_clean_margin=float(np.mean([r['clean_margin'] for r in rr])),
                        mean_post_margin=float(np.mean([r['post_margin'] for r in rr])),
                        mean_shift=float(np.mean([r['donor_or_block_shift'] for r in rr])),
                        mean_recovery=float(np.mean([r['fraction_of_donor_swap'] for r in rr])),
                        n_restricted_flip=sum(r['restricted_rival_preferred'] for r in rr),
                        n_full_donor=sum(r['full_vocab_donor_wins'] for r in rr),
                        n_full_target=sum(r['full_vocab_target_wins'] for r in rr)))
    return out


def ordered_pairs(rows):
    by=defaultdict(list)
    for r in rows:by[r['lang'],r['template']].append(r)
    return [sorted(a,key=lambda r:r['expected_amount']) for k,a in sorted(by.items())]


def choose(qualified,perlang):
    case=ordered_pairs(qualified)
    discover=[]; holdout=[]
    for l in ('en','bg'):
        local=[p for p in case if p[0]['lang']==l]
        units=('day','hour','week','month')
        sampled=[]
        for u in units:
            q=next((p for p in local if p[0]['unit']==u),None)
            if q is not None:sampled.append(q)
        for q in local:
            if len(sampled)>=perlang:break
            if q not in sampled:sampled.append(q)
        sampled=sampled[:perlang]
        discover.extend(x for q in sampled for x in q)
        holdout.extend(x for q in local if q not in sampled for x in q)
    return discover,holdout


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--inputs',type=Path,default=Path('scale-binding/data/optional_fresh_single.json'))
    p.add_argument('--behavior-driver',type=Path,default=Path('scale-binding/behavior'))
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('results'))
    p.add_argument('--threads',type=int,default=6)
    p.add_argument('--per-language',type=int,default=4)
    p.add_argument('--head-test-layers',type=int,nargs='*')
    p.add_argument('--residual-layers',type=int,nargs='+')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--validate-data',action='store_true')
    p.add_argument('--gate-released',action='store_true')
    a=p.parse_args()
    tok=Tokenizer.from_file(str(a.assets/'tokenizer.json'))
    rows,pairs=load_rows(a.inputs,tok)
    # Test the non-model exact mask helper and deterministic panel construction.
    simple=torch.tensor([[True,True,True,True],[False,True,True,True]])
    mock=make_mask(2,4,simple,[(1,torch.tensor([3,3]),torch.tensor([1,1]))],None,4)
    assert not mock[:,1,3,1].any() and mock[:,0,3,1].all() and mock[:,1,2,1].all()
    assert [len(x) for x in choose(rows,4)]==[16,32]
    if a.validate_data:
        print(len(rows),'verified raw prompt arms, 24 reciprocal pairs, numerical mask test passed')
        return
    if not a.gate_released:
        p.error('Only run actual mechanistic inference after behavior gate release.')
    a.out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(a.behavior_driver.resolve()))
    import run_gate as behavior
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    model=Gemma3ForCausalLM.from_pretrained(a.assets,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa')
    model.eval()
    audit={'audited_languages_shots':[],'batch_standalone_top_token_equal':0,'batch_standalone_probe_logit_max_abs_difference':0.}
    if a.resume and (a.out/'panels.json').exists():
        groups=json.loads((a.out/'panels.json').read_text())
        byid={r['id']:r for r in rows}
        ds=[byid[x] for x in groups['discovery']]
        ho=[byid[x] for x in groups['holdout']]
        audit=groups['gate_behavior_audit']
        print('resuming exact behavior-gated discovery and holdout',len(ds),len(ho),flush=True)
    else:
        b=[]
        for lang in ('en','bg'):
            rs=[dict(r,run_ids=r['raw_ids']) for r in rows if r['lang']==lang]
            b.extend(behavior.run(model,tok,rs,9,audit))
        write(a.out/'greedy_baseline.csv',b)
        print('greedy baseline done',len(b),flush=True)
        byid={r['id']:r for r in b}
        # Restricted 4-versus-7 margins at the diagnostic space are an additional, separate gate.
        good=[]
        for group in ordered_pairs(rows):
            if not all(byid[r['id']]['exact'] for r in group):
                continue
            if not all(int(byid[r['id']]['first_token'])==tok.token_to_id('▁') for r in group):
                continue
            good.extend(group)
        eligible=[]
        for l in ('en','bg'):
            x=[r for r in good if r['lang']==l]
            if not x:continue
            model_input=torch.zeros(len(x),max(len(r['ids']) for r in x),dtype=torch.long)
            am=torch.zeros_like(model_input)
            for i,r in enumerate(x):
                model_input[i,-len(r['ids']):]=torch.tensor(r['ids']);am[i,-len(r['ids']):]=1
            with torch.inference_mode():
                z=model(input_ids=model_input,attention_mask=am,position_ids=(am.cumsum(-1)-1).clamp(min=0),
                        use_cache=False,logits_to_keep=1).logits[:,0]
            mm=z[torch.arange(len(x)),torch.tensor([r['candidate'] for r in x])]-z[torch.arange(len(x)),torch.tensor([r['other'] for r in x])]
            for j in range(0,len(x),2):
                if (mm[j:j+2]>0).all():eligible.extend(x[j:j+2])
        ids=[r['id'] for r in eligible]
        ds,ho=choose(eligible,a.per_language)
        groups=dict(gate_behavior_audit=audit,eligible_arms=ids,discovery=[r['id'] for r in ds],holdout=[r['id'] for r in ho])
        write(a.out/'panels.json',groups)
    if not ds or any(sum(r['lang']==l for r in ds)<4 for l in ('en','bg')):
        print('insufficient eligible reciprocal behavior; stopping mechanistic tests',flush=True)
        return
    T0=time.monotonic()
    work=Session(model,ds,quick_checks=a.resume)
    residual=[]
    existing=a.out/'residual_per_arm.csv'
    if a.resume and existing.exists():
        for r in csv.DictReader(existing.open()):
            for k in ('layer','target'):r[k]=int(r[k])
            for k in ('clean_margin','post_margin','donor_or_block_shift','fraction_of_donor_swap'):r[k]=float(r[k])
            for k in ('restricted_rival_preferred','full_vocab_donor_wins','full_vocab_target_wins'):r[k]=r[k]=='True'
            residual.append(r)
    done={l for l in range(work.L) if sum(r['layer']==l for r in residual)==len(ds)*2}
    for layer in (a.residual_layers or range(work.L)):
        assert 0<=layer<work.L
        if layer in done:
            continue
        for role in ('digit','answer'):
            z=work.residual(layer,role)
            residual.extend(summarize(work,'resid_pre',z,dict(layer=layer,position=role)))
        write(a.out/'residual_per_arm.csv',residual)
        write(a.out/'residual_summary.csv',groupstats(residual,('lang','layer','position')))
        print('residual layer',layer,'/',work.L-1,'seconds',round(time.monotonic()-T0),flush=True)
    # Infer candidate answer writers from the first substantial change at layer boundaries.
    means={}
    for l in sorted({r['layer'] for r in residual}):
        means[l]=np.mean([r['fraction_of_donor_swap'] for r in residual if r['layer']==l and r['position']=='answer'])
    fastest=max((l for l in means if l-1 in means),key=lambda l:means[l]-means[l-1])
    approaching=([16,17,fastest-1] if a.residual_layers else [15,16,17,fastest-1,fastest-2,fastest])
    layers=sorted(set(a.head_test_layers or approaching).intersection(range(work.L)))
    reads={l:work.capture_heads(l) for l in layers}
    heads=[]
    for l in layers:
        identity=work.heads({l:tuple(range(work.H))},reads,full=True,self_patch=True)
        assert torch.equal(identity,work.logits),(l,(identity-work.logits).abs().max().item())
        for h in range(work.H):
            z=work.heads({l:(h,)},reads)
            heads.extend(summarize(work,'head_graft',z,dict(layer=l,head=h)))
        print('head discovery layer',l,flush=True)
    hg=groupstats(heads,('lang','layer','head'))
    numeration=defaultdict(list)
    for r in hg:numeration[r['layer'],r['head']].append(r['mean_recovery'])
    tops=sorted(numeration,key=lambda k:float(np.mean(numeration[k])),reverse=True)[:2]
    write(a.out/'head_discovery.csv',hg)
    write(a.out/'head_nomination.json',dict(layers=layers,steepest_answer_resid_transition=fastest,chosen_heads=tops,
                                                mean_recoveries={f'{l}H{h}':float(np.mean(v)) for (l,h),v in numeration.items()}))
    del work
    if not ho:
        print('no held-out eligible notes',flush=True);return
    hold=Session(model,ho,quick_checks=bool(a.residual_layers))
    together={l:tuple(h for u,h in tops if u==l) for l in set(u for u,h in tops)}
    reads={l:hold.capture_heads(l) for l in together}
    ctests=[(f'L{l}H{h}',{l:(h,)}) for l,h in tops]+[('joint',together)]
    final=[]
    for label,cs in ctests:
        for mode in ('sufficiency','edge_block','nearby_edge_control'):
            if mode=='sufficiency':
                z=hold.heads(cs,reads)
            else:
                z=hold.block(cs,nearby=mode=='nearby_edge_control')
            final.extend(summarize(hold,mode,z,dict(head_set=label)))
    write(a.out/'heldout_per_arm.csv',final)
    write(a.out/'heldout_summary.csv',groupstats(final,('lang','tag','head_set')))
    write(a.out/'mechanistic_audit.json',dict(holdout=hold.audit,behavior=audit))
    print('all mechanistic tests complete',flush=True)

if __name__=='__main__':main()
