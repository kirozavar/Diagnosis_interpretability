"""L10H3 native and common-final-RoPE competition in archived rival-priority notes."""
import argparse,csv,gc,json,tempfile
from collections import defaultdict
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto as T,helper as H,numpy_helper
import onnxruntime as ort

L=10;HEAD=3
NAMES=("owner","first_rival","nearest_unqueried")
COMMON=(3,6,9,12,16,20,24,32,40)


def csv_write(path,rows):
    cols=list(dict.fromkeys(k for r in rows for k in r))
    if not cols:raise ValueError(f"No data for {path}")
    with path.open("w",encoding="utf-8",newline="") as f:
        q=csv.DictWriter(f,fieldnames=cols);q.writeheader();q.writerows(rows)


def graph(src,dst,cfg):
    m=onnx.load(str(src),load_external_data=False)
    g=m.graph;site={x.name:x for x in g.node}; parents={y:x for x in g.node for y in x.output}
    ini={v.name:v for v in g.initializer}
    p=f"/model/layers.{L}/self_attn/"
    h,dh=cfg["num_attention_heads"],cfg["head_dim"]
    qpre=site[p+"q_norm/Mul_1"];kpre=site[p+"k_norm/Mul_1"]
    qraw=site[p+"q_norm/Cast"];kraw=site[p+"k_norm/Cast"]
    cos=site[p+"Mul"].input[1];sin=site[p+"Mul_1"].input[1]
    assert site[p+"Mul"].input[0]==qpre.output[0] and site[p+"Mul_2"].input[0]==kpre.output[0]
    assert site[p+"Mul_2"].input[1]==cos and site[p+"Mul_3"].input[1]==sin
    qrot=site[p+"Add"];krot=site[p+"Add_1"]
    raw=site[p+"MatMul"]; soft=site[p+"Softmax"]
    assert raw.op_type=="MatMul" and soft.op_type=="Softmax"
    def scalar_const(s):
        return float(numpy_helper.to_array(next(a.t for a in parents[s].attribute if a.type==onnx.AttributeProto.TENSOR)).item())
    scale=[]
    for name in raw.input:
        x=parents[name];assert x.op_type=="Mul"
        scale.append(scalar_const(x.input[1]))
    gamma=(numpy_helper.to_array(ini[qpre.input[1]]).copy(),numpy_helper.to_array(ini[kpre.input[1]]).copy())
    while g.node[-1].name!=soft.name:g.node.pop()
    del g.output[:]
    specs={
        "q_proj":(qraw.output[0],["B",h,"S",dh]),"k_proj":(kraw.output[0],["B",1,"S",dh]),
        "q_pre":(qpre.output[0],["B",h,"S",dh]),"k_pre":(kpre.output[0],["B",1,"S",dh]),
        "q_rot":(qrot.output[0],["B",h,"S",dh]),"k_rot":(krot.output[0],["B",1,"S",dh]),
        "q_scaled":(raw.input[0],["B",h,"S",dh]),"k_scaled":(raw.input[1],["B",h,dh,"S"]),
        "cos":(cos,["B",1,"S",dh]),"sin":(sin,["B",1,"S",dh]),
        "raw":(raw.output[0],["B",h,"S","S"]),"masked":(soft.input[0],["B",h,"S","S"]),"prob":(soft.output[0],["B",h,"S","S"]),
    }
    for n,sh in specs.values():g.output.append(H.make_tensor_value_info(n,T.FLOAT,sh))
    used={y for n in g.node for y in n.input}
    for l in reversed(range(len(g.initializer))):
        if g.initializer[l].name not in used: del g.initializer[l]
    for l in reversed(range(len(g.input))):
        if g.input[l].name not in used: del g.input[l]
    assert abs(scale[0]*scale[1]-(cfg["query_pre_attn_scalar"]**-.5))<1e-8
    manifest=dict(layer=L,head=HEAD,scale_factors=scale,taps={k:x[0] for k,x in specs.items()},
                  rope_theta=cfg["rope_local_base_freq"],rms_epsilon=cfg["rms_norm_eps"],inputs=[v.name for v in g.input])
    onnx.save(m,str(dst))
    return manifest,gamma


def feed(sess,cfg,examples):
    b=len(examples);t=max(len(r["ids"]) for r in examples)
    ids=np.full((b,t),cfg["pad_token_id"],np.int64); mask=np.zeros_like(ids);pos=np.zeros_like(ids)
    for i,r in enumerate(examples):
        z=r["ids"];ids[i,:len(z)]=z;mask[i,:len(z)]=1;pos[i,:len(z)]=np.arange(len(z))
    v=dict(input_ids=ids,position_ids=pos,attention_mask=mask)
    allowed={x.name for x in sess.get_inputs()}
    for n in allowed:
        if n.startswith("past_key_values."):
            v[n]=np.zeros((b,cfg["num_key_value_heads"],0,cfg["head_dim"]),np.float32)
    return {k:x for k,x in v.items() if k in allowed}


def rotate(v,c,s):
    a,b=np.split(v,2,axis=-1)
    return v*c+np.concatenate([-b,a],axis=-1)*s


def trig(p,d,theta):
    inv=1.0/theta**(np.arange(0,d,2,dtype=np.float32)/d)
    x=np.asarray(p,dtype=np.float32)[...,None]*inv
    x=np.concatenate([x,x],axis=-1)
    return np.cos(x),np.sin(x)


def score(q,k,lags,theta,scale):
    c,s=trig(-np.asarray(lags),q.shape[-1],theta)
    return scale*np.sum(q*rotate(k,c,s),axis=-1)


def lse(x):
    m=np.max(x)
    return float(m+np.log(np.exp(x-m).sum()))


def stages(obs,cfg,manifest,gamma,rows):
    errors={}
    q,k=obs["q_pre"],obs["k_pre"]
    for typ,gg in zip(("q","k"),gamma):
        a=obs[typ+"_proj"]
        b=a*(1/np.sqrt(np.mean(a*a,axis=-1,keepdims=True)+manifest["rms_epsilon"]))*gg
        errors[typ+"_rmsnorm"]=float(np.max(np.abs(b-obs[typ+"_pre"])))
    seq=q.shape[2];dd=cfg["head_dim"]
    c,s=trig(np.arange(seq),dd,manifest["rope_theta"])
    valid=np.array([np.arange(seq)<len(r["ids"]) for r in rows])[:,None,:,None]
    errors["trig_cos"]=float(np.max(np.abs(obs["cos"]-c[None,None])*valid))
    errors["trig_sin"]=float(np.max(np.abs(obs["sin"]-s[None,None])*valid))
    errors["q_rotary"]=float(np.max(np.abs(rotate(q,obs["cos"],obs["sin"])-obs["q_rot"])*valid))
    errors["k_rotary"]=float(np.max(np.abs(rotate(k,obs["cos"],obs["sin"])-obs["k_rot"])*valid))
    a,b=manifest["scale_factors"]
    errors["q_scale"]=float(np.max(np.abs(obs["q_scaled"]-obs["q_rot"]*a)*valid))
    errors["k_scale"]=float(np.max(np.abs(obs["k_scaled"].transpose(0,1,3,2)-obs["k_rot"]*b)*valid))
    assert max(errors.values())<4e-5,errors
    return errors


def mention_roles(r,slot):
    pos=lambda x:x["positions"][0]
    mention=sorted(r["mentions"],key=pos)
    q=r["key_positions"][slot]
    owner=[x for x in mention if x["owner_slot"]==slot]
    assert len(owner)==1,(r["id"],slot,mention)
    rival=[x for x in mention if x["owner_slot"]==1-slot]
    assert len(rival)==1,(r["id"],slot,mention)
    ret={"owner":owner[0],"first_rival":rival[0]}
    if r["condition"] in ("P","Q"):
        unqueried=[x for x in mention if x["owner_slot"] not in (0,1)]
        assert len(unqueried)==1,(r["id"],mention)
        ret["nearest_unqueried"]=unqueried[0]
        assert pos(ret["first_rival"])<pos(ret["owner"])<pos(ret["nearest_unqueried"]),(r["id"],ret)
        assert ret["first_rival"]["positions"][-1]<q and ret["owner"]["positions"][-1]<q
        assert (ret["nearest_unqueried"]["positions"][-1]<q)==(r["condition"]=="Q"),(r["id"],q,ret)
    else:
        assert r["condition"]=="A" and len(mention)==2
        assert ret["owner"]["positions"][-1]<q
        assert (ret["first_rival"]["positions"][-1]<q)==(slot==1)
    assert len({tuple(x["positions"]) for x in ret.values()})==len(ret)
    return ret


def measure(r,i,obs,manifest,out,detail,seen):
    theta=manifest["rope_theta"];sc=np.prod(manifest["scale_factors"])
    slots=(0,1) if r["condition"]=="A" else (0,)
    eps=0.
    for slot in slots:
        qpos=r["key_positions"][slot]
        q=obs["q_pre"][i,HEAD,qpos]
        vec={}; raw={};prob={}; native_lag={}; visible={}; role_out={}
        mentions=mention_roles(r,slot)
        for tag,d in mentions.items():
            pos=np.array(d["positions"])
            lag=qpos-pos
            vec[tag]=obs["k_pre"][i,0,pos]
            raw[tag]=obs["raw"][i,HEAD,qpos,pos]
            prob[tag]=obs["prob"][i,HEAD,qpos,pos]
            vis=pos<=qpos
            np.testing.assert_array_equal(obs["masked"][i,HEAD,qpos,pos][vis],raw[tag][vis])
            assert np.all(prob[tag][~vis]==0) and np.all(obs["masked"][i,HEAD,qpos,pos][~vis]<-1e9)
            assert np.all(vis) or np.all(~vis)
            visible[tag]=bool(np.all(vis))
            reconstructed=score(q,vec[tag],lag,theta,sc)
            eps=max(eps,float(np.max(np.abs(reconstructed-raw[tag]))))
            assert eps<2e-5,(r["id"],eps)
            native_lag[tag]=lag
            role_out[tag]=d["drug"]
            if int(r["target_slot"])==0:
                for j,k in enumerate(pos):
                    detail.append(dict(id=r["id"],note_id=r["note_id"],lang=r["lang"],condition=r["condition"],
                                       phase_slot=slot,role=tag,drug=d["drug"],subword=j,token_id=r["ids"][k],
                                       key_position=int(k),lag=int(lag[j]),visible=bool(vis[j]),
                                       raw_score=float(raw[tag][j]),actual_probability=float(prob[tag][j])))
        note_key=r["note_id"],slot
        actual=[q,*[vec[z] for z in mentions],*[raw[z] for z in mentions]]
        if note_key in seen:
            for a,b in zip(seen[note_key],actual):np.testing.assert_array_equal(a,b)
        else:
            assert r["target_slot"]==0
            seen[note_key]=actual
        if r["target_slot"]!=0:continue
        leng={tag:len(v) for tag,v in raw.items()}
        anchors={tag+"_end":int(x[-1]) for tag,x in native_lag.items() if visible[tag]}
        anchors["midpoint_visible"]=int(np.rint(np.mean(list(anchors.values()))))
        anchors.update({f"common_{a}":a for a in COMMON})
        meta=dict(id=r["id"],note_id=r["note_id"],condition=r["condition"],phase_slot=slot,
                  lang=r["lang"], template=r["template"],order=r["order"],digit_order=r["digit_order"],
                  source_digit_position=qpos,n_names=len(mentions),
                  genuinely_all_names_visible=all(visible.values()),causal_visible_count=sum(visible.values()),
                  owner_drug=role_out["owner"],first_rival_drug=role_out["first_rival"],
                  nearest_unqueried_drug=role_out.get("nearest_unqueried"),
                  **{tag+"_end_lag":int(arr[-1]) for tag,arr in native_lag.items()},
                  **{tag+"_attention_mass":float(arr.sum()) for tag,arr in prob.items()},
                  **{tag+"_subword_count":n for tag,n in leng.items()})
        def entry(mode, vals, end=None):
            info={}; rank=None
            for metric,func in (("subword_mean",lambda a:float(np.mean(a))),("lse",lse),
                                ("logmeanexp",lambda a:lse(a)-np.log(len(a)))):
                points={k:func(v) for k,v in vals.items()}
                winners=sorted(points,key=lambda k:(-points[k],k))
                info.update({f"{tag}_{metric}":float(val) for tag,val in points.items()})
                info[f"winner_{metric}"]=winners[0] if len(winners)>1 else None
                info[f"rank_{metric}"]=" > ".join(winners) if len(winners)>1 else None
                for role in ("first_rival","nearest_unqueried"):
                    info[f"owner_minus_{role}_{metric}"]=float(points["owner"]-points[role]) if role in points else None
            out.append({**meta,"mode":mode,"common_end_lag":end,**info})
        entry("native_raw",raw)
        entry("native_visible",{tag:v for tag,v in raw.items() if visible[tag]})
        for endname,d in anchors.items():
            t={tag:score(q,v,d+(arr-arr[-1]),theta,sc) for tag,v in vec.items() for arr in [native_lag[tag]]}
            entry("equal_"+endname,t,end=d)
    return eps


def summarize(rows):
    by=defaultdict(list)
    for r in rows:by[r["condition"],r["lang"],r["phase_slot"],r["mode"]].append(r)
    result=[]
    for (c,l,s,mode),v in sorted(by.items()):
        r=dict(condition=c,lang=l,phase_slot=s,mode=mode,n_notes=len(v),
               n_genuine_native_competitions=sum(p["genuinely_all_names_visible"] for p in v))
        for kind in ("subword_mean","lse","logmeanexp"):
            for name in NAMES:r[f"{name}_wins_{kind}"]=sum(p[f"winner_{kind}"]==name for p in v)
            for name in NAMES[1:]:
                key=f"owner_minus_{name}_{kind}"
                x=np.array([p[key] for p in v if p[key] is not None])
                r[f"mean_{key}"]=float(x.mean()) if len(x) else None
                r[f"owner_beats_{name}_{kind}"]=int(np.sum(x>0))
            ranks=defaultdict(int)
            for p in v:
                if p[f"rank_{kind}"]:ranks[p[f"rank_{kind}"]]+=1
            r[f"ranks_{kind}"]=dict(ranks)
        result.append(r)
    return result


def load_notes(fact,base):
    f=json.loads(fact.read_text());a=json.loads(base.read_text())
    rows=[r for r in f if r["condition"] in ("P","Q")]+[r for r in a if r["condition"]=="A"]
    rows.sort(key=lambda r:(r["condition"],r["lang"],r["note_id"],r["target_slot"]))
    assert len(rows)%2==0
    assert {r["condition"] for r in rows}=={"A","P","Q"}
    for x,y in zip(rows[::2],rows[1::2]):
        assert x["note_id"]==y["note_id"] and x["target_slot"]==0 and y["target_slot"]==1
        assert x["mentions"]==y["mentions"] and x["key_positions"]==y["key_positions"]
        j=x["key_positions"][-1]+1
        assert x["ids"][:j]==y["ids"][:j]
        for s in ((0,1) if x["condition"]=="A" else (0,)):mention_roles(x,s)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("assets","factorial","baseline","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--threads",type=int,default=6)
    p.add_argument("--quick-per-condition-language",type=int,default=0,
                   help="If set, run a small note count per cell before a full run")
    a=p.parse_args()
    cfg=json.loads((a.assets/"config.json").read_text())
    rows=load_notes(a.factorial,a.baseline)
    seen={};out=[];detail=[];checks={}
    opt=ort.SessionOptions();opt.intra_op_num_threads=a.threads;opt.enable_cpu_mem_arena=False;opt.enable_mem_pattern=False
    assert a.batch%2==0 and a.quick_per_condition_language>=0
    a.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="priority-qk-") as tmp:
        path=Path(tmp)/"prefix.onnx";print("Building graph",flush=True)
        man,gam=graph(a.assets/"model.onnx",path,cfg);gc.collect()
        print("Loading graph",flush=True)
        sess=ort.InferenceSession(str(path),sess_options=opt,providers=["CPUExecutionProvider"]);path.unlink()
        packs=[]
        if a.quick_per_condition_language:
            grp=defaultdict(list)
            for r in rows:grp[r["condition"],r["lang"]].append(r)
            packs.append(("quick",[r for group in grp.values() for r in group[:2*a.quick_per_condition_language]]))
        packs.append(("full",rows))
        names=man["taps"]
        for label,rr in packs:
            out=[];detail=[];seen={};checks={}
            for pos in range(0,len(rr),a.batch):
                batch=rr[pos:pos+a.batch]
                t=dict(zip(names,sess.run(list(names.values()),feed(sess,cfg,batch))))
                for k,v in stages(t,cfg,man,gam,batch).items():checks[k]=max(checks.get(k,0),v)
                for i,r in enumerate(batch):
                    e=measure(r,i,t,man,out,detail,seen)
                    checks["relative_raw_score_error"]=max(checks.get("relative_raw_score_error",0),e)
                print(label,pos+len(batch),"/",len(rr),flush=True)
            data=summarize(out)
            where=a.out if label=="full" else a.out/"quick";where.mkdir(exist_ok=True)
            csv_write(where/"per_note_phase_mode.csv",out)
            csv_write(where/"per_subword.csv",detail)
            csv_write(where/"summary.csv",data)
            saved=dict(n_query_prompts=len(rr),n_unique_notes=len(rr)//2,n_note_phase_cells=len(seen),graph=man,
                       max_audit_residuals=checks,paired_query_states_bitwise_same=True,
                       notes="C-prime P and C-double-prime Q focal slot. A focal rival and the P focal unqueried mention are hidden; the hidden raw score and offset-equalized inclusion are hypothetical. Equalizing final RoPE phase retains contextual Q/K and all earlier position effects.",
                       summary=data)
            (where/"summary.json").write_text(json.dumps(saved,indent=2,allow_nan=False)+"\n")
    del sess
    gc.collect()
    print("QK done",flush=True)


if __name__=="__main__":
    main()
