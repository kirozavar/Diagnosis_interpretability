"""Small inspectable FP32 Gemma 3 270M eager replay using ONNX-mapped arrays."""
from pathlib import Path
import math
import numpy as np
import torch
import torch.nn.functional as F


class Model:
    def __init__(self,weights_dir,cfg):
        self.cfg=cfg
        self.n=int(cfg["num_hidden_layers"]);self.h=int(cfg["num_attention_heads"])
        self.d=int(cfg["head_dim"]);self.c=int(cfg["hidden_size"]);self.eps=float(cfg["rms_norm_eps"])
        assert cfg["num_key_value_heads"]==1 and cfg["hidden_activation"]=="gelu_pytorch_tanh"
        assert not cfg.get("attention_bias") and cfg.get("attn_logit_softcapping") is None
        assert cfg.get("final_logit_softcapping") is None
        self.weights={}
        for p in Path(weights_dir).glob("*.npy"):
            self.weights[p.stem]=torch.from_numpy(np.load(p,mmap_mode="c",allow_pickle=False))
        self.embedding=self.weights["model.embed_tokens.weight"]
        assert self.embedding.shape==(cfg["vocab_size"],self.c)
        self.rope_cache={}

    def rms(self,z,w):
        return z*(1./torch.sqrt((z*z).mean(dim=-1,keepdim=True)+self.eps))*(w+1.)

    def phase(self,t,local):
        key=(t,local)
        if key not in self.rope_cache:
            theta=self.cfg["rope_local_base_freq"] if local else self.cfg["rope_theta"]
            f=1./(theta**(torch.arange(0,self.d,2,dtype=torch.float32)/self.d))
            angle=torch.arange(t,dtype=torch.float32)[:,None]*f[None]
            angle=torch.cat((angle,angle),dim=-1)
            self.rope_cache[key]=angle.cos()[None,None],angle.sin()[None,None]
        return self.rope_cache[key]

    @staticmethod
    def rotate(z,trig):
        a,b=z.chunk(2,dim=-1);c,s=trig
        return z*c+torch.cat((-b,a),dim=-1)*s

    def forward(self,ids,mask,choice_ids,capture=False,track=False,patch=None,
                source_layers=(),track_receivers=True,start_layer=0,start_resid=None,capture_resids=False):
        """Forward/patched readouts. Intervene before the named operation.

        patch(kind, layer, tensor) for q/k/v pre-RMS lane residual B,H,T,C,
        head value mixtures B,H,T,D before o_proj, mlp pre-RMS B,T,C, or
        final pre-RMS B,T,C (layer=n). Return the tensor (or None for no change).
        """
        if not isinstance(ids,torch.Tensor):ids=torch.as_tensor(ids,dtype=torch.int64)
        if not isinstance(mask,torch.Tensor):mask=torch.as_tensor(mask,dtype=torch.bool)
        if not isinstance(choice_ids,torch.Tensor):choice_ids=torch.as_tensor(choice_ids,dtype=torch.int64)
        mask=mask.bool()
        b,t=ids.shape
        assert tuple(choice_ids.shape)==(b,2)
        assert not torch.any(mask[:,1:] & ~mask[:,:-1])
        writer={}; receiver={};head_taps={};head_nodes={};resids={};source={}
        record_writers=capture or (track and track_receivers)
        qkv_layers=getattr(patch,"qkv_layers",range(self.n)) if patch is not None else ()
        def inject(kind,l,z):
            a=patch(kind,l,z) if patch is not None else None
            return z if a is None else a
        def rec(kind,l,z):
            z=inject(kind,l,z)
            if track and track_receivers:
                z.retain_grad()
                receiver[kind,l]=z
            return z
        def weights(l,k):return self.weights[f"model.layers.{l}.{k}.weight"]
        x=F.embedding(ids,self.embedding)*math.sqrt(self.c) if start_resid is None else start_resid
        if track:x.requires_grad_(True)
        if record_writers:writer[-1,"embed",0]=x.detach()
        pos=torch.arange(t)
        causal=(pos[None,:]<=pos[:,None])[None,None]&mask[:,None,None,:]
        localmask=(pos[None,:]>pos[:,None]-self.cfg["sliding_window"])[None,None]&causal
        for l in range(start_layer,self.n):
            if capture_resids:resids[l]=x.detach()
            wn=weights(l,"input_layernorm")
            v0=x[:,None].expand(b,self.h,t,self.c)
            # Keep each receiver lane differentiably distinct even with GQA.
            # K/V projections share parameters but each head receives its own path.
            if (track and track_receivers) or capture or l in qkv_layers:
                qx=rec("q",l,v0.clone());kx=rec("k",l,v0.clone());vx=rec("v",l,v0.clone())
                q=torch.einsum("bhtc,hdc->bhtd",self.rms(qx,wn),weights(l,"self_attn.q_proj").reshape(self.h,self.d,self.c))
                k=F.linear(self.rms(kx,wn),weights(l,"self_attn.k_proj"))
                v=F.linear(self.rms(vx,wn),weights(l,"self_attn.v_proj"))
            else:
                z=self.rms(x,wn)
                q=F.linear(z,weights(l,"self_attn.q_proj")).reshape(b,t,self.h,self.d).transpose(1,2)
                k=F.linear(z,weights(l,"self_attn.k_proj"))[:,None]
                v=F.linear(z,weights(l,"self_attn.v_proj"))[:,None]
            q=self.rms(q,weights(l,"self_attn.q_norm"))
            k=self.rms(k,weights(l,"self_attn.k_norm"))
            local=self.cfg["layer_types"][l]=="sliding_attention"
            trig=self.phase(t,local)
            q=self.rotate(q,trig);k=self.rotate(k,trig)
            sq=math.sqrt(float(self.cfg["query_pre_attn_scalar"])**(-.5))
            score=(q*sq)@(k*sq).transpose(-1,-2)
            score=score.masked_fill(~(localmask if local else causal),-torch.inf)
            attn=torch.softmax(score,dim=-1)
            if l in source_layers:
                source[l]=(attn.detach(),v.expand(b,self.h,t,self.d).detach())
            h=inject("head",l,attn@v)
            if track:
                h.retain_grad();head_nodes[l]=h
            if capture:head_taps[l]=h.detach()
            mat=weights(l,"self_attn.o_proj")
            out=F.linear(h.transpose(1,2).reshape(b,t,-1),mat)
            gamma=weights(l,"post_attention_layernorm")+1
            rscale=(1./torch.sqrt((out*out).mean(dim=-1,keepdim=True)+self.eps))*gamma
            if record_writers:
                # The per-head writers sum to the native post-attention branch.
                # This splits the realized factor, but the live forward graph
                # still differentiates through the full nonlinear RMSNorm.
                projected=torch.einsum("bhtd,chd->bhtc",h.detach(),mat.reshape(self.c,self.h,self.d))
                writes=projected*rscale.detach()[:,None]
                for j in range(self.h):writer[l,"head",j]=writes[:,j]
            x=x+out*rscale
            y=rec("mlp",l,x.clone()) if (track or patch is not None) else x
            z=self.rms(y,weights(l,"pre_feedforward_layernorm"))
            z=F.gelu(F.linear(z,weights(l,"mlp.gate_proj")),approximate="tanh")*F.linear(z,weights(l,"mlp.up_proj"))
            z=self.rms(F.linear(z,weights(l,"mlp.down_proj")),weights(l,"post_feedforward_layernorm"))
            if record_writers:writer[l,"mlp",0]=z.detach()
            x=x+z
        z=rec("final",self.n,x.clone()) if (track or patch is not None) else x
        end=mask.sum(-1)-1
        i=torch.arange(b)
        last=self.rms(z[i,end],self.weights["model.norm.weight"])
        logits=(last[:,None]*F.embedding(choice_ids,self.embedding)).sum(-1)
        return dict(logits=logits,heads=head_taps,writers=writer,receivers=receiver,head_nodes=head_nodes,source=source,resids=resids)
