"""Gemma 3 1B matched C→A medication-name patches and native span attention."""
import argparse,csv,json,re,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from transformers.masking_utils import create_causal_mask,create_sliding_window_causal_mask
from transformers.models.gemma3.modeling_gemma3 import apply_rotary_pos_emb
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scale-binding/behavior'))
from run_gate import load,ids_for,write
ROLE_TERMS={
'en':{'relation':r'after|unlike|although','cessation':r'discontinued|finished|stopped|completed','clause_verb':r'began|started|continued|lasted|treatment','status':r'already|previously|active|separate|new|prior'},
'bg':{'relation':r'след като|след|за разлика|въпреки че','cessation':r'спирането|приключил|прекратения|прекратен|приключилият','clause_verb':r'започнат|започнало|продължил|продължило|проведено','status':r'вече|по-рано|текущият|активният|отделния|предходният'}
}
WR,WH,MR,MH=16,3,17,2

def make_cases(p,tok):
    rows=json.loads(p.read_text());a={}
    maps={}
    for r in rows:
        if r['condition'] not in ('A','C') or r['template']>=4 or r['target_slot']!=0:continue
        cid=(r['lang'],r['template'],r['order'],r['digit_order'])
        maps[(r['condition'],cid)]=r
    for (c,j),rr in sorted(maps.items()):
        if c!='A':continue
        l,frame,ordr,dord=j
        oo=maps[('C',j)];rv=maps[('C',(l,frame,1-ordr,dord))]
        ids0=rr['ids'];p0=rr['source_token_positions'][0]
        for x,k in [(oo,0),(rv,1)]:
            p1=x['source_token_positions'][k]
            assert [x['ids'][n] for n in p1]==[ids0[n] for n in p0]
            assert x['amounts']==rr['amounts'] and max(p1)<x['key_positions'][0]
        assert ids_for(tok,rr['text'])==rr['ids']
        a[(l,frame,ordr,dord)]=(rr,oo,rv)
    assert len(a)==32
    return a
def chunk(rr,n):
    for i in range(0,len(rr),n):yield rr[i:i+n]

class Native:
    def __init__(self,model,rr):
        self.model=model;self.core=model.model
        self.rows=rr;B=len(rr);T=max(len(r) for r in rr)
        self.ids=torch.zeros(B,T,dtype=torch.long)
        self.mask=torch.zeros_like(self.ids)
        self.offset=[]
        for i,r in enumerate(rr):
            k=T-len(r);self.offset.append(k)
            self.ids[i,k:]=torch.as_tensor(r)
            self.mask[i,k:]=1
        self.off=np.array(self.offset);self.pos=(self.mask.cumsum(1)-1).clamp(min=0);self.cp=torch.arange(T)
        self.x0=self.core.embed_tokens(self.ids)
        d=dict(config=model.config,input_embeds=self.x0,attention_mask=self.mask,cache_position=self.cp,past_key_values=None,position_ids=self.pos)
        self.masks=dict(full_attention=create_causal_mask(**d),sliding_attention=create_sliding_window_causal_mask(**d))
        self.ropes=dict(full_attention=self.core.rotary_emb(self.x0,self.pos),sliding_attention=self.core.rotary_emb_local(self.x0,self.pos))
        self.ii=torch.arange(B)
    def loc(self,p):
        p=np.array(p)
        return torch.as_tensor(p+self.off.reshape((-1,)+(1,)*(p.ndim-1)))
    def step(self,x,l,edge=None):
        layer=self.core.layers[l]; typ=layer.attention_type
        am=self.masks[typ]
        if edge:
            B,T=self.ids.shape
            if am is None:
                cm=(self.cp[None,:]<=self.cp[:,None])
                if typ=='sliding_attention':
                    cm&=self.cp[None,:]>self.cp[:,None]-self.model.config.sliding_window
                am=cm[None,None]&self.mask[:,None,None,:].bool()
            am=am.expand(B,4,T,T).clone()
            for row,head,q,idx in edge:
                if idx:
                    am[row,head,q,idx]=False if am.dtype==torch.bool else torch.finfo(am.dtype).min
        return layer(x,position_embeddings_global=self.ropes['full_attention'],position_embeddings_local=self.ropes['sliding_attention'],
                     attention_mask=am,position_ids=self.pos,past_key_values=None,use_cache=False,cache_position=self.cp)[0]
    def cache(self,end):
        xs=[self.x0]
        for l in range(end):xs.append(self.step(xs[-1],l))
        return xs
    def tail(self,x,start,end):
        for l in range(start,end):x=self.step(x,l)
        return x
    def writer(self,x,point):
        block=self.core.layers[WR]
        obs={};sl=slice(WH*256,(WH+1)*256)
        def p0(m,ins):obs['h']=ins[0][self.ii,point,sl].detach().float()
        def p1(m,ins):obs['Wsum']=ins[0][self.ii,point].detach().float()
        h0=block.self_attn.o_proj.register_forward_pre_hook(p0);h1=block.post_attention_layernorm.register_forward_pre_hook(p1)
        try:x1=self.step(x,WR)
        finally:h0.remove();h1.remove()
        w=block.self_attn.o_proj.weight[:,sl].float()
        ln=block.post_attention_layernorm
        inv=(obs['Wsum'].square().mean(-1,keepdim=True)+ln.eps).rsqrt()
        write_vec=(obs['h']@w.T)*inv*(1.+ln.weight.float())
        return x1[self.ii,point],write_vec
    def right_rope(self,l,point):
        typ=self.core.layers[l].attention_type
        return [r[self.ii,point] for r in self.ropes[typ]]
    def QK(self,x,l):
        layer=self.core.layers[l]; at=layer.self_attn; z=layer.input_layernorm(x); shp=(*z.shape[:-1],-1,256)
        q=at.q_norm(at.q_proj(z).view(shp).transpose(1,2))
        k=at.k_norm(at.k_proj(z).view(shp).transpose(1,2))
        return apply_rotary_pos_emb(q,k,*self.ropes[layer.attention_type])
    def matchkey(self,x,point):
        block=self.core.layers[MR]
        h=block.input_layernorm(x)
        k=block.self_attn.k_norm(block.self_attn.k_proj(h)).float()
        co,si=self.right_rope(MR,point);a,b=k.chunk(2,-1)
        return (k*co+torch.cat([-b,a],-1)*si).float()
    def score_m19(self,q,x,point):
        s=self.core.layers[MR].self_attn.scaling
        return (q*self.matchkey(x,point)).sum(-1)*s

def span_offsets(tok,r):
    en=tok.encode(r['text'],add_special_tokens=False)
    if en.ids[0]==2:ii=en.ids; off=en.offsets
    else:ii=[2]+en.ids;off=[(0,0)]+en.offsets
    assert ii==r['ids']
    note=r['note']; n0=r['text'].index(note); spans={}
    for cat,pat in ROLE_TERMS[r['lang']].items():
        spans[cat]=[(m.group(0),[j for j,(u,v) in enumerate(off) if v>n0+m.start() and u<n0+m.end()]) for m in re.finditer(r'(?<!\w)(?:'+pat+r')(?!\w)',note,re.I)]
    return spans

def read_scan(datas,rows,tok):
    stats=[];allspan=[span_offsets(tok,r) for r in rows]
    for l,x in enumerate(datas['states'][:17]):
        ns=datas['native'];q,k=ns.QK(x,l)
        # Native SDPA score scaling; causal lookback is shorter than window here.
        s=ns.core.layers[l].self_attn.scaling
        for i,r in enumerate(rows):
            role_positions={'owner':r['source_token_positions'][0],
                            'rival':r['source_token_positions'][1],
                            'focal_digit':[r['key_positions'][0]]}
            for dst,pos in role_positions.items():
                pt=torch.as_tensor(np.array(pos)+ns.off[i])
                zz=torch.einsum('hpd,td->hpt',q[i,:,pt].float(),k[i,0].float())*s
                visible=(torch.arange(zz.shape[-1])[None]<=pt[:,None])&ns.mask[i,None].bool()
                prob=zz.masked_fill(~visible[None],-torch.inf).softmax(-1)
                for cat,items in allspan[i].items():
                    for term,indices in items:
                        idx=torch.as_tensor(np.array([j for j in indices if j<len(ns.rows[i])],dtype=int)+ns.off[i],dtype=torch.long)
                        values=prob[:,:,idx].sum(-1).mean(-1) if len(idx) else torch.zeros(4)
                        nv=sum(j<=pos[-1] for j in indices)
                        assert nv or not bool(values.any())
                        for h,value in enumerate(values):
                            stats.append(dict(lang=r['lang'],id=r['id'],note_id=r['note_id'],template=r['template'],layer=l,head=h,destination=dst,role_token=cat,term=term,token_positions=';'.join(map(str,indices)),n_visible=nv,attention_mass=float(value)))
    return stats

@torch.inference_mode()
def run(a,model,tok,cases):
    out=[];att=[];baseline=[]
    for lang in ('en','bg'):
        cs=[(k,v) for k,v in cases.items() if k[0]==lang]
        for pp in chunk(cs,a.batch):
            case,triples=list(zip(*pp))
            rec,owner,rival=map(list,zip(*triples))
            full=Native(model,[r['ids'] for r in rec])
            qual=full.cache(MR)
            qq,kk=full.QK(qual[MR],MR)
            q=qq[:,MH,-1].float()
            digit=full.loc([r['key_positions'][0] for r in rec]);dig2=full.loc([r['key_positions'][1] for r in rec])
            k_native=kk[full.ii,0,digit].float();k_second=kk[full.ii,0,dig2].float()
            attn_scale=full.core.layers[MR].self_attn.scaling
            base2=(q*k_second).sum(-1)*attn_scale
            # Causal truncation of the recipient at the first-digit token; the read query stays fixed
            # from the real full A prompt, so the intervention cannot change the comparator.
            ns=Native(model,[r['ids'][:r['key_positions'][0]+1] for r in rec]); xs=ns.cache(WR)
            tgt=ns.loc([r['key_positions'][0] for r in rec])
            rp=ns.loc([r['source_token_positions'][0] for r in rec])
            r17,writer0=ns.writer(xs[WR],tgt)
            tz=ns.score_m19(q,r17,tgt)
            drift=((q*k_native).sum(-1)*attn_scale-tz).abs().max().item()
            assert drift<.18,drift
            for i,r in enumerate(rec):
                baseline.append(dict(lang=lang,a_id=r['id'],baseline_digit_qk=float(tz[i]),baseline_margin=float(tz[i]-base2[i]),diag_native_digit_qk=float((q[i]*k_native[i]).sum()*attn_scale),drift=drift))
            for role,d in [('owner',owner),('rival',rival)]:
                slot=int(role=='rival')
                # Truncate donors only after the focal C digit (covers all inspected name/verb positions).
                dn=Native(model,[r['ids'][:r['key_positions'][0]+1] for r in d]); ds=dn.cache(WR); dp=dn.loc([r['source_token_positions'][slot] for r in d])
                if role=='owner': # Both identities/roles are represented once per balanced C list.
                    att.extend(read_scan(dict(native=dn,states=ds),d,tok))
                for l in a.layers:
                    v=xs[l].clone(); v[ns.ii[:,None],rp]=ds[l][dn.ii[:,None],dp]
                    if l==0:assert torch.equal(v,xs[0])
                    art,wr=ns.writer(ns.tail(v,l,WR),tgt)
                    transfer=ns.score_m19(q,(r17.float()+(wr-writer0)).to(r17.dtype),tgt)-tz
                    through=ns.score_m19(q,art,tgt)-tz
                    if l==0:
                        assert through.abs().max().item()==0
                        assert transfer.abs().max().item()<1e-5
                    for i,(r,w) in enumerate(zip(rec,d)):
                        out.append(dict(lang=lang,frame=r['template'],order=r['order'],digit_order=r['digit_order'],drug=r['drug'],a_id=r['id'],donor_id=w['id'],
                                        donor_note_id=w['note_id'],donor_role=role,layer=l,
                                        writer_only_delta=float(transfer[i]),all_paths_delta=float(through[i]),a_base_digit_qk=float(tz[i]),a_base_margin=float(tz[i]-base2[i]),writer_change_l2=float((wr[i]-writer0[i]).norm())))
            print('sweep',lang,pp[0][0][1],'cases',len(pp),'finished',flush=True)
            write(a.out/'sweep.csv',out);write(a.out/'attention.csv',att);write(a.out/'baseline.csv',baseline)
    (a.out/'audit.json').write_text(json.dumps({'matched_A_recipients':len(cases),'layers':a.layers,'identity_l0':True,'writer':f'L{WR}H{WH}','matcher':f'L{MR}H{MH}',
        'path':'fixed unpatched full-A query, first-digit K; replace only L16H3 native normalized head write in otherwise clean pre-L17 residual; all paths comparison'},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--assets',type=Path,default=Path('scale-binding/assets'));p.add_argument('--inputs',type=Path,default=Path('binding-shortcuts/data/inputs.json'));p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,default=6);p.add_argument('--batch',type=int,default=16);p.add_argument('--layers',type=int,nargs='+',default=list(range(17)));p.add_argument('--smoke',action='store_true');a=p.parse_args()
    model,tok=load(a.assets,a.threads,'bfloat16')
    cases=make_cases(a.inputs,tok)
    if a.smoke:cases={k:v for k,v in cases.items() if k[1:]==(0,0,0)}
    a.out.mkdir(parents=True,exist_ok=True)
    run(a,model,tok,cases)
