"""Gemma 270M matched note-drug swaps, causal K-side tracing through L11H2."""
import argparse,csv,gc,json
from pathlib import Path
import tempfile
import numpy as np
import onnx
from onnx import TensorProto as T,helper as H,numpy_helper
import onnxruntime as ort

END=11
HEAD=2
EARLY=tuple(range(END))


def graph(src,dst,cfg):
    m=onnx.load(str(src),load_external_data=False)
    g=m.graph; n=g.node
    node=next(x for x in n if x.name==f"/model/layers.{END}/self_attn/MatMul")
    q,k=node.input
    score=node.output[0]
    while n[-1].output[0]!=score:
        n.pop()
    def val(name,t,shape): return H.make_tensor_value_info(name,t,shape)
    def const(a,name): g.initializer.append(numpy_helper.from_array(np.asarray(a),name))
    def init(a,name): const(np.asarray(a,dtype=np.int64),name)
    width=cfg['hidden_size']; heads=cfg['num_attention_heads']; dh=cfg['head_dim']; wo=heads*dh
    init(HEAD,"screen_head")
    const(np.array(-np.inf,np.float32),"screen_neg_inf")
    resid={}; written={}; probabilities={}; hooks=[]
    for l in range(END+1):
        p=f"/model/layers.{l}/"
        norm=next(x for x in n if x.name==p+"input_layernorm/Cast")
        raw=norm.input[0]
        consumers=[]
        for i,x in enumerate(n):
            for j,a in enumerate(x.input):
                if a==raw and x.name.startswith(p) and x.op_type!="Shape":
                    x.input[j]=f"resid_patched{l}";consumers.append(i)
        assert consumers and raw==('/model/embed_tokens/Mul_output_0' if l==0 else f'/model/layers.{l-1}/Add_1_output_0')
        at=consumers[0]
        init(l,f"layer_scalar{l}")
        for offset,op in enumerate([
            H.make_node("Gather",["enable_resid",f"layer_scalar{l}"],[f"resid_select{l}"],axis=0),
            H.make_node("And",[f"resid_select{l}","resid_mask"],[f"resid_choose{l}"]),
            H.make_node("Where",[f"resid_choose{l}","resid_value",raw],[f"resid_patched{l}"])]):
            n.insert(at+offset,op)
        resid[l]=raw
        if l==END: continue
        i,sm=next((i,x) for i,x in enumerate(n) if x.name.startswith(p+"self_attn/") and x.op_type=="Softmax")
        axis=next(a.i for a in sm.attribute if a.name=="axis")
        assert axis in (-1,3)
        score_in=sm.input[0]; sm.input[0]=f"edge_score{l}"
        for offset,op in enumerate([
            H.make_node("Gather",["enable_edge",f"layer_scalar{l}"],[f"edge_select{l}"],axis=0),
            H.make_node("And",[f"edge_select{l}","edge_mask"],[f"edge_choose{l}"]),
            H.make_node("Where",[f"edge_choose{l}","screen_neg_inf",score_in],[sm.input[0]])]):
            n.insert(i+offset,op)
        probabilities[l]=sm.output[0]
        i,wr=next((i,x) for i,x in enumerate(n) if x.name==p+"self_attn/o_proj/MatMul")
        origin=wr.input[0]; wr.input[0]=f"written_patched{l}";written[l]=origin
        parents={y:x for x in n for y in x.output}
        r=parents[origin]; tr=parents[r.input[0]]
        assert r.op_type=="Reshape" and tr.op_type=="Transpose"
        assert list(next(a.ints for a in tr.attribute if a.name=="perm"))==[0,2,1,3]
        assert list(next(w.dims for w in g.initializer if w.name==wr.input[1]))==[wo,width]
        for offset,op in enumerate([
            H.make_node("Gather",["enable_write",f"layer_scalar{l}"],[f"write_select{l}"],axis=0),
            H.make_node("And",[f"write_select{l}","write_mask"],[f"write_choose{l}"]),
            H.make_node("Where",[f"write_choose{l}","write_value",origin],[wr.input[0]])]):
            n.insert(i+offset,op)
        hooks.append(dict(layer=l,resid=raw,attention_value_before_o_proj=origin,attention_softmax=sm.name))
    del g.output[:]
    for name,dtype,sh in [
        ("digit_indices",T.INT64,["B",2,2]),("answer_indices",T.INT64,["B",2]),("score_indices",T.INT64,["B",2,3]),
        ("enable_resid",T.BOOL,[END+1]),("resid_mask",T.BOOL,["B","S",1]),("resid_value",T.FLOAT,["B","S",width]),
        ("enable_write",T.BOOL,[END+1]),("write_mask",T.BOOL,["B","S",wo]),("write_value",T.FLOAT,["B","S",wo]),
        ("enable_edge",T.BOOL,[END+1]),("edge_mask",T.BOOL,["B",heads,"S","S"]),
    ]:
        g.input.append(val(name,dtype,sh))
    for src,var in ((q,"q_h"),(k,"k_h"),(score,"s_h")):
        n.append(H.make_node("Gather",[src,"screen_head"],[var],axis=1))
    n.append(H.make_node("Transpose",["k_h"],["k_by_token"],perm=[0,2,1]))
    for datum,ids,label,sh in [("q_h","answer_indices","q_read",["B",dh]),
                              ("k_by_token","digit_indices","k_read",["B",2,dh]),
                              ("s_h","score_indices","score_read",["B",2])]:
        n.append(H.make_node("GatherND",[datum,ids],[label]))
        g.output.append(val(label,T.FLOAT,sh))
    for kind,ds,wd in (("r",resid,width),("h",written,wo)):
        for l,raw in ds.items():
            n.append(H.make_node("GatherND",[raw,"digit_indices"],[f"{kind}{l}_read"]))
            g.output.append(val(f"{kind}{l}_read",T.FLOAT,["B",2,wd]))
    for l,p in probabilities.items():
        name=f"p{l}_audit"
        n.append(H.make_node("Identity",[p],[name]))
        g.output.append(val(name,T.FLOAT,["B",heads,"S","S"]))
    used={y for x in n for y in x.input}
    for l in reversed(range(len(g.initializer))):
        if g.initializer[l].name not in used: del g.initializer[l]
    for l in reversed(range(len(g.input))):
        if g.input[l].name not in used: del g.input[l]
    onnx.save(m,str(dst))
    return dict(q=q,k=k,score=score,prior_layers=hooks)


def prep(s,cfg,examples):
    lens=np.array([len(r['ids']) for r in examples]); b=len(examples); t=max(lens)
    ids=np.full((b,t),cfg['pad_token_id'],np.int64); mask=np.zeros_like(ids); pos=np.zeros_like(ids)
    for i,r in enumerate(examples):
        z=r['ids']; ids[i,:len(z)]=z; mask[i,:len(z)]=1;pos[i,:len(z)]=np.arange(len(z))
    feed=dict(input_ids=ids,position_ids=pos,attention_mask=mask)
    keys=np.array([r['key_positions'] for r in examples]); units=np.array([r['unit_positions'] for r in examples])
    ind=np.broadcast_to(np.arange(b)[:,None],keys.shape)
    feed.update(digit_indices=np.stack([ind,keys],-1),answer_indices=np.stack([np.arange(b),lens-1],axis=1),
                score_indices=np.stack([ind,np.broadcast_to((lens-1)[:,None],keys.shape),keys],-1))
    nhead=cfg['num_attention_heads'];dh=cfg['head_dim'];wo=nhead*dh
    valid={x.name for x in s.get_inputs()}
    for name in valid:
        if name.startswith('past_key_values.'):
            feed[name]=np.zeros((b,cfg['num_key_value_heads'],0,dh),np.float32)
    feed.update(enable_resid=np.zeros(END+1,bool),resid_mask=np.zeros((b,t,1),bool),
                resid_value=np.zeros((b,t,cfg['hidden_size']),np.float32),
                enable_write=np.zeros(END+1,bool),write_mask=np.zeros((b,t,wo),bool),
                write_value=np.zeros((b,t,wo),np.float32),
                enable_edge=np.zeros(END+1,bool),edge_mask=np.zeros((b,nhead,t,t),bool))
    return {k:x for k,x in feed.items() if k in valid},keys,units


class Run:
    def __init__(self,s,cfg,rows,batch):
        self.s=s;self.cfg=cfg;self.rows=rows
        self.batches=[]
        for i in range(0,len(rows),batch):
            sl=slice(i,min(i+batch,len(rows)))
            self.batches.append((sl,*prep(s,cfg,rows[sl])))
    def __call__(self,mode=None,l=None,j=None,values=None,pose="digit",capture=False):
        got={}; nominal=["q_read","k_read","score_read"]
        for sl,feed,pd,pu in self.batches:
            spec=feed.copy()
            pos=pd if pose=="digit" else pu
            b=np.arange(len(pos))[:,None]
            fields=nominal.copy()
            if capture:
                fields += [f"r{i}_read" for i in range(END+1)] + [f"h{i}_read" for i in EARLY]
            if mode in ("resid","write","edge"):
                tag=mode
                for n in spec:
                    if n.startswith(f"{tag}_") or n==f"enable_{tag}": spec[n]=spec[n].copy()
                spec[f"enable_{tag}"][l]=True
            if mode=="resid":
                spec["resid_mask"][b,pos,0]=True
                spec["resid_value"][b,pos,:]=values[sl]
            if mode=="write":
                d=self.cfg["head_dim"]; section=slice(j*d,(j+1)*d)
                spec["write_mask"][b,pos,section]=True
                spec["write_value"][b,pos,section]=values[sl,:,:,][...,section]
            if mode=="edge":
                fields.append(f"p{l}_audit")
                for i,r in enumerate(self.rows[sl]):
                    for slot,span in enumerate(r["source_token_positions"]):
                        if pose=="unit":
                            start=r["source_token_positions"][0][0]
                            span=list(range(start-2*len(span)-1+slot*len(span),start-len(span)-1+slot*len(span)))
                        spec["edge_mask"][i,j,pd[i,slot],span]=True
            outputs=dict(zip(fields,self.s.run(fields,spec)))
            if mode=="edge":
                audit=outputs.pop(f"p{l}_audit")
                assert not audit[spec["edge_mask"]].any()
                assert np.max(np.abs(audit.sum(axis=-1)-1)*spec["attention_mask"][:,None,:])<5e-6
            for key,x in outputs.items():
                got.setdefault(key,[]).append(x)
        return {k:np.concatenate(v) for k,v in got.items()}


def ratio(q,k):
    dots=np.einsum("nd,nsd->ns",q,k)
    return dots[:,0]-dots[:,1]


def verify(p):
    dot=ratio(p["q_read"],p["k_read"])
    real=p["score_read"][:,0]-p["score_read"][:,1]
    err=float(np.max(np.abs(dot-real)))
    assert err<1e-4,err
    return err


def write_csv(p,rows):
    cols=list(dict.fromkeys(k for r in rows for k in r))
    with p.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=cols); writer.writeheader(); writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--records",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--wait-for",type=Path)
    p.add_argument("--threads",type=int,default=5)
    p.add_argument("--batch",type=int,default=16)
    a=p.parse_args()
    if a.wait_for and not a.wait_for.is_file(): p.error("Stage 1 not complete")
    cfg=json.loads((a.assets/"config.json").read_text())
    rows=json.loads(a.records.read_text())
    ix={r["id"]:i for i,r in enumerate(rows)}; peer=np.array([ix[r["key_peer"]] for r in rows])
    assert np.array_equal(peer[peer],np.arange(len(rows)))
    lang=np.array([r["lang"] for r in rows]); template=np.array([r["template"] for r in rows])
    s=np.array([2*r["target_slot"]-1 for r in rows])
    opts=ort.SessionOptions(); opts.intra_op_num_threads=a.threads
    opts.enable_cpu_mem_arena=False;opts.enable_mem_pattern=False
    a.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="binding-key-") as tmp:
        path=Path(tmp)/"truncated.onnx"
        print("Building truncated key graph",flush=True)
        hooks=graph(a.assets/"model.onnx",path,cfg);gc.collect()
        print("Loading truncated key graph",flush=True)
        sess=ort.InferenceSession(str(path),sess_options=opts,providers=["CPUExecutionProvider"]);path.unlink()
        run=Run(sess,cfg,rows,a.batch)
        clean=run(capture=True); clean_unit=run(capture=True,pose="unit") if False else None
        check=verify(clean)
        q,k=clean["q_read"],clean["k_read"]
        base=ratio(q,k)
        replay=run(mode="resid",l=END,values=clean[f"r{END}_read"])
        np.testing.assert_array_equal(replay["score_read"],clean["score_read"])
        check=max(check,verify(replay))
        relation=[]
        report=[]
        def record(kind,label,value,real=None,l=None,head=None):
            shift=s*(value-base); actual=(s*(real-base)) if real is not None else None
            for i,r in enumerate(rows):
                relation.append(dict(id=r["id"],lang=r["lang"],template=r["template"],query=r["drug"],target_slot=r["target_slot"],
                                     mode=kind,label=label,layer=l,head=head,donorward_key_shift=float(shift[i]),
                                     real_qk_shift=float(actual[i]) if actual is not None else None,
                                     leaves_key_only_rank_for_donor=bool(s[i]*value[i]>0)))
            for ln in ("en","bg"):
                for split,mask in (("all",lang==ln),("discovery",(lang==ln)&(template<4)),("holdout",(lang==ln)&(template>=4))):
                    z=shift[mask]
                    report.append(dict(mode=kind,label=label,layer=l,head=head,lang=ln,split=split,n=len(z),
                                       mean_donorward_key_shift=float(z.mean()),positive=int((z>0).sum()),
                                       mean_actual_qk_shift=float(actual[mask].mean()) if actual is not None else None,
                                       recipient_ranked_before=int(np.sum(s[mask]*base[mask]<0)),
                                       donor_ranked_after=int(np.sum(s[mask]*value[mask]>0))))
        def keyout(result):
            nonlocal check
            check=max(check,verify(result))
            return ratio(q,result["k_read"]),ratio(result["q_read"],result["k_read"])
        record("whole_note_swap","whole_note",ratio(q,k[peer]),ratio(q[peer],k[peer]))
        record("q_only_note_swap","q_only",ratio(q[peer],k))
        for cols,name in (((0,),"first"),((1,),"second"),((0,1),"both")):
            kp=k.copy()
            for col in cols: kp[:,col]=k[peer,col]
            record("K_only",name,ratio(q,kp))
        for l in range(END+1):
            o=run(mode="resid",l=l,values=clean[f"r{l}_read"][peer])
            kf,rf=keyout(o);record("digit_resid_pre",f"L{l}",kf,rf,l=l)
            print("Residual",l,flush=True)
        for l in EARLY:
            for h in range(cfg["num_attention_heads"]):
                o=run(mode="write",l=l,j=h,values=clean[f"h{l}_read"][peer])
                kf,rf=keyout(o);record("digit_head_write",f"L{l}H{h}",kf,rf,l=l,head=h)
            print("Head output",l,flush=True)
        selected={}
        for ln in ("en","bg"):
            candidates=[r for r in report if r["mode"]=="digit_head_write" and r["lang"]==ln and r["split"]=="discovery"]
            selected[ln]=sorted(candidates,key=lambda x:-x["mean_donorward_key_shift"])[:3]
        for l,h in sorted({(x["layer"],x["head"]) for v in selected.values() for x in v}):
            for pos,description in (("digit","own_drug_to_digit"),("unit","prefix_control_to_digit")):
                o=run(mode="edge",l=l,j=h,pose=pos)
                kf,rf=keyout(o)
                record("block_head_edge",f"{description}/L{l}H{h}",kf,rf,l=l,head=h)
                # Re-evaluate the exact key difference from the blocked contexts as a contrast.
                # This hold-q counterfactual measures assignment sensitivity after changing sender access.
                record("blocked_K_only_peer_swap",f"{description}/L{l}H{h}",ratio(q,o["k_read"][peer]),None,l=l,head=h)
            print("Edge necessity",l,h,flush=True)
    write_csv(a.out/"per_prompt.csv",relation);write_csv(a.out/"screen.csv",report)
    payload=dict(n=len(rows),stage=2,layer=END,head=HEAD,graph=hooks,qk_score_dot_max_abs_error=check,
                 self_resid_patch_exact=True,selected_discovery=selected,rows=report,
                 key_transfer_description="donorward change in first-minus-second L11H2 pre-softmax score with same recipient q; it isolates QK, not logits/OV",
                 signed_win_definition="positive means donor note assignment moves QK rank toward the requested drug's new slot",
                 limitations=["same two drug identities throughout; note assignment swaps lexical prefixes not only abstract target role",
                              "upstream head-output transplant measures sufficiency of the write at digit positions, not direct sender-specific necessity",
                              "edge loss with own drug source vs prefix controls is not equal-distance and does not exhaust intermediate routes"])
    (a.out/"summary.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
    print("Done",flush=True)


if __name__=="__main__":
    main()
