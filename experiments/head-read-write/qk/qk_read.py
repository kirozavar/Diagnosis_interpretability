"""Audit L10H3 note-name QK readout and fixed-vector final-RoPE lag interventions."""
import argparse,csv,gc,json,tempfile
from collections import defaultdict
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto as T,helper as H,numpy_helper
import onnxruntime as ort

LAYER=10
HEAD=3
ANCHORS=list(range(0,41))
COMMON=(0,3,6,9,12,16,20,24,32,40)


def csv_write(path,rows):
    cols=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",encoding="utf-8",newline="") as f:
        q=csv.DictWriter(f,fieldnames=cols);q.writeheader();q.writerows(rows)


def graph(src,dst,cfg):
    m=onnx.load(str(src),load_external_data=False)
    g=m.graph; nodes={x.name:x for x in g.node}; parents={y:x for x in g.node for y in x.output}
    ini={v.name:v for v in g.initializer}
    p=f"/model/layers.{LAYER}/self_attn/"
    h,dh=cfg["num_attention_heads"],cfg["head_dim"]
    qpre=nodes[p+"q_norm/Mul_1"];kpre=nodes[p+"k_norm/Mul_1"]
    qraw=nodes[p+"q_norm/Cast"];kraw=nodes[p+"k_norm/Cast"]
    cos=nodes[p+"Mul"].input[1];sin=nodes[p+"Mul_1"].input[1]
    assert nodes[p+"Mul"].input[0]==qpre.output[0] and nodes[p+"Mul_2"].input[0]==kpre.output[0]
    assert nodes[p+"Mul_2"].input[1]==cos and nodes[p+"Mul_3"].input[1]==sin
    qrot=nodes[p+"Add"];krot=nodes[p+"Add_1"]
    raw=nodes[p+"MatMul"]; soft=nodes[p+"Softmax"]
    assert raw.op_type=="MatMul" and soft.op_type=="Softmax"
    def scalar_const(s):
        return float(numpy_helper.to_array(next(a.t for a in parents[s].attribute if a.type==onnx.AttributeProto.TENSOR)).item())
    scale=[]
    for name in raw.input:
        x=parents[name]
        assert x.op_type=="Mul"
        scale.append(scalar_const(x.input[1]))
    qgamma=numpy_helper.to_array(ini[qpre.input[1]]).copy()
    kgamma=numpy_helper.to_array(ini[kpre.input[1]]).copy()
    while g.node[-1].name!=soft.name:g.node.pop()
    del g.output[:]
    specs={
        "q_proj":(qraw.output[0],["B",h,"S",dh]),"k_proj":(kraw.output[0],["B",1,"S",dh]),
        "q_pre":(qpre.output[0],["B",h,"S",dh]),"k_pre":(kpre.output[0],["B",1,"S",dh]),
        "q_rot":(qrot.output[0],["B",h,"S",dh]),"k_rot":(krot.output[0],["B",1,"S",dh]),
        "q_scaled":(raw.input[0],["B",h,"S",dh]),"k_scaled":(raw.input[1],["B",h,dh,"S"]),
        "cos":(cos,["B",1,"S",dh]),"sin":(sin,["B",1,"S",dh]),
        "raw":(raw.output[0],["B",h,"S","S"]),
        "masked":(soft.input[0],["B",h,"S","S"]),
        "prob":(soft.output[0],["B",h,"S","S"]),
    }
    for n,sh in specs.values():g.output.append(H.make_tensor_value_info(n,T.FLOAT,sh))
    used={y for n in g.node for y in n.input}
    for l in reversed(range(len(g.initializer))):
        if g.initializer[l].name not in used:del g.initializer[l]
    for l in reversed(range(len(g.input))):
        if g.input[l].name not in used:del g.input[l]
    assert abs(scale[0]*scale[1]-(cfg["query_pre_attn_scalar"]**-.5))<1e-8
    manifest=dict(layer=LAYER,head=HEAD,scale_factors=scale,taps={k:x[0] for k,x in specs.items()},
                  rope_theta=cfg["rope_local_base_freq"],rms_epsilon=cfg["rms_norm_eps"],
                  inputs=[v.name for v in g.input])
    onnx.save(m,str(dst))
    return manifest,(qgamma,kgamma)


def inputs(s,cfg,examples):
    lens=np.array([len(r["ids"]) for r in examples]); b=len(examples); t=int(max(lens))
    ids=np.full((b,t),cfg["pad_token_id"],np.int64); mask=np.zeros_like(ids); pos=np.zeros_like(ids)
    for i,r in enumerate(examples):
        z=r["ids"];ids[i,:len(z)]=z;mask[i,:len(z)]=1;pos[i,:len(z)]=np.arange(len(z))
    feed=dict(input_ids=ids,position_ids=pos,attention_mask=mask)
    valid={x.name for x in s.get_inputs()}
    for n in valid:
        if n.startswith("past_key_values."):
            feed[n]=np.zeros((b,cfg["num_key_value_heads"],0,cfg["head_dim"]),np.float32)
    return {k:x for k,x in feed.items() if k in valid}


def rot_half(v):
    a,b=np.split(v,2,axis=-1)
    return np.concatenate([-b,a],axis=-1)


def rotate(v,c,s):
    return v*c+rot_half(v)*s


def cos_sin(position,d,theta):
    # HF uses duplicated frequencies (rather than adjacent interleaving).
    omega=1.0/(theta**(np.arange(0,d,2,dtype=np.float32)/d))
    a=np.asarray(position,dtype=np.float32)[...,None]*omega
    a=np.concatenate([a,a],axis=-1)
    return np.cos(a),np.sin(a)


def relative_score(q,k,lags,theta,scale):
    # Relative lag = query position minus key position; hold representation fixed
    # and express query phase at zero by rotating K by the negative lag.
    c,s=cos_sin(-np.asarray(lags),q.shape[-1],theta)
    return scale*np.sum(q*rotate(k,c,s),axis=-1)


def lse(x):
    m=np.max(x,axis=-1)
    return m+np.log(np.exp(x-m[...,None]).sum(axis=-1))


def contrast(o,r):
    return np.mean(o,axis=-1)-np.mean(r,axis=-1),lse(o)-lse(r)


def record(out,detail,lag_rows,archive,r,i,taps,theta,scale,raw_diff_tol=2e-5):
    n=len(r["ids"])
    d=r["key_positions"]
    mentions=sorted(r["mentions"],key=lambda x:x["owner_slot"])
    assert [x["owner_slot"] for x in mentions]==[0,1] and len(mentions[0]["positions"])==len(mentions[1]["positions"])
    for slot,qpos in enumerate(d):
        o=np.asarray(mentions[slot]["positions"]); rival=np.asarray(mentions[1-slot]["positions"])
        assert np.all(o[1:]>o[:-1]) and np.all(rival[1:]>rival[:-1])
        q=taps["q_pre"][i,HEAD,qpos]
        ko=taps["k_pre"][i,0,o];kr=taps["k_pre"][i,0,rival]
        lo=qpos-o; lr=qpos-rival
        nat_o=taps["raw"][i,HEAD,qpos,o];nat_r=taps["raw"][i,HEAD,qpos,rival]
        re_o=relative_score(q,ko,lo,theta,scale);re_r=relative_score(q,kr,lr,theta,scale)
        eps=max(float(np.max(np.abs(nat_o-re_o))),float(np.max(np.abs(nat_r-re_r))))
        if eps>raw_diff_tol: raise AssertionError(f"Native relative score reconstruction error {eps}, {r['id']}")
        mo=taps["masked"][i,HEAD,qpos,o];mr=taps["masked"][i,HEAD,qpos,rival]
        po=taps["prob"][i,HEAD,qpos,o];pr=taps["prob"][i,HEAD,qpos,rival]
        vis_o=(o<=qpos)&(o>qpos-512);vis_r=(rival<=qpos)&(rival>qpos-512)
        assert np.all(po[~vis_o]==0) and np.all(pr[~vis_r]==0)
        np.testing.assert_array_equal(mo[vis_o],nat_o[vis_o]);np.testing.assert_array_equal(mr[vis_r],nat_r[vis_r])
        assert np.all(mo[~vis_o]<-1e9) and np.all(mr[~vis_r]<-1e9)
        assert np.all(vis_o)
        natural_competition=bool(np.all(vis_r))
        exact=archive.get((r["note_id"],slot))
        replay=max(abs(float(po.sum())-float(exact["owner_mass"])),
                   abs(float(pr.sum())-float(exact["distractor_mass"]))) if exact else None
        if replay is not None and replay>2e-5:raise AssertionError(f"Archive attention mass mismatch {r['id']}: {replay}")
        plen=len(o)
        # Shared anchor is end-of-name lag; both subword runs are moved to
        # identical lag geometry and compared at the same focal digit Q.
        delta=np.arange(plen-1,-1,-1)
        assert np.array_equal(lo,lo[-1]+delta) and np.array_equal(lr,lr[-1]+delta)
        lattice=np.asarray(ANCHORS)[:,None]+delta
        so=relative_score(q,ko,lattice,theta,scale);sr=relative_score(q,kr,lattice,theta,scale)
        refmean,reflse=contrast(nat_o,nat_r)
        zero_mean,zero_lse=contrast(relative_score(q,ko,np.zeros(plen),theta,scale),
                                    relative_score(q,kr,np.zeros(plen),theta,scale))
        base=dict(id=r["id"],note_id=r["note_id"],lang=r["lang"],condition=r["condition"],phase_slot=slot,
                  query_slot=int(r["target_slot"]),template=r["template"],order=r["order"],digit_order=r["digit_order"],
                  owner=mentions[slot]["drug"],rival=mentions[1-slot]["drug"],query_token_position=int(qpos),
                  owner_positions=json.dumps(o.tolist()),rival_positions=json.dumps(rival.tolist()),
                  owner_end_lag=int(lo[-1]),rival_end_lag=int(lr[-1]),n_name_tokens=plen,
                  genuine_visible_competition=natural_competition,owner_attention_mass=float(po.sum()),rival_attention_mass=float(pr.sum()),
                  native_raw_mean_gap=float(refmean),native_raw_logsumexp_gap=float(reflse),
                  native_masked_logsumexp_gap=float(reflse) if natural_competition else None,
                  raw_all_zero_relative_phase_mean_gap=float(zero_mean),
                  raw_all_zero_relative_phase_logsumexp_gap=float(zero_lse),
                  native_actual_owner_mean_raw_score=float(nat_o.mean()),native_actual_rival_mean_raw_score=float(nat_r.mean()),
                  q_norm=float(np.linalg.norm(q)),owner_k_mean_norm=float(np.linalg.norm(ko,axis=1).mean()),
                  rival_k_mean_norm=float(np.linalg.norm(kr,axis=1).mean()),
                  real_relative_reconstruction_max_error=eps,archive_attention_mass_max_error=replay)
        if natural_competition:
            logmass=float(np.log(po.sum())-np.log(pr.sum()))
            assert abs(logmass-float(reflse))<5e-5
            base["native_mass_log_ratio"]=logmass
        else:base["native_mass_log_ratio"]=None
        for anchor,lag in (("earlier_owner",int(lo[-1])),("rival",int(lr[-1])),("midpoint",int(np.rint((lo[-1]+lr[-1])/2)))):
            aligned_lag=lag+delta
            ao=relative_score(q,ko,aligned_lag,theta,scale);ar=relative_score(q,kr,aligned_lag,theta,scale)
            am,al=contrast(ao,ar)
            base[f"{anchor}_anchor_end_lag"]=lag
            base[f"{anchor}_equal_mean_gap"]=float(am)
            base[f"{anchor}_equal_logsumexp_gap"]=float(al)
        out.append(base)
        for tag,positions,lags,score,ps,valid,masked in (
            ("owner",o,lo,nat_o,po,vis_o,mo),("rival",rival,lr,nat_r,pr,vis_r,mr)):
            for j,k in enumerate(positions):
                detail.append(dict(id=r["id"],note_id=r["note_id"],lang=r["lang"],condition=r["condition"],phase_slot=slot,
                                   role=tag,subword=j,token_id=r["ids"][k],key_position=int(k),lag=int(lags[j]),
                                   visible=bool(valid[j]),raw_score=float(score[j]),
                                   masked_score=float(masked[j]) if valid[j] else None,actual_probability=float(ps[j])))
        a,b=contrast(so,sr)
        for j,lag in enumerate(ANCHORS):
            lag_rows.append(dict(id=r["id"],note_id=r["note_id"],lang=r["lang"],condition=r["condition"],phase_slot=slot,
                                 template=r["template"],common_name_end_lag=lag,owner_mean_raw_score=float(so[j].mean()),
                                 rival_mean_raw_score=float(sr[j].mean()),equal_mean_gap=float(a[j]),equal_logsumexp_gap=float(b[j]),
                                 owner_raw_at_common_minus_native=float(so[j].mean()-nat_o.mean()),
                                 rival_raw_at_common_minus_native=float(sr[j].mean()-nat_r.mean())))
        # Save normalized pre-rotary vectors to permit independent phase rescoring.
        yield (r["id"],slot,q,ko,kr,lo,lr)


def scalar_check(t,rs,cfg,manifest,gamma):
    errors={}
    q,k=t["q_pre"],t["k_pre"]
    for typ,gg in zip(("q","k"),gamma):
        a=t[typ+"_proj"]
        b=a*(1/np.sqrt(np.mean(a*a,axis=-1,keepdims=True)+manifest["rms_epsilon"]))*gg
        errors[typ+"_rmsnorm"]=float(np.max(np.abs(b-t[typ+"_pre"])))
    seq=q.shape[2];dd=cfg["head_dim"]
    c,s=cos_sin(np.arange(seq),dd,manifest["rope_theta"])
    # Model position IDs continue through the right padding; only valid token
    # positions matter. Some exports assign 0 at pad, ignored in this audit.
    valid=np.array([np.arange(seq)<len(r["ids"]) for r in rs])[:,None,:,None]
    errors["trig_cos"]=float(np.max(np.abs(t["cos"]-c[None,None])*valid))
    errors["trig_sin"]=float(np.max(np.abs(t["sin"]-s[None,None])*valid))
    errors["q_rotary"]=float(np.max(np.abs(rotate(q,t["cos"],t["sin"])-t["q_rot"])*valid))
    errors["k_rotary"]=float(np.max(np.abs(rotate(k,t["cos"],t["sin"])-t["k_rot"])*valid))
    sc=manifest["scale_factors"]
    errors["q_scale"]=float(np.max(np.abs(t["q_scaled"]-t["q_rot"]*sc[0])*valid))
    ks=t["k_scaled"].transpose(0,1,3,2)
    errors["k_scale"]=float(np.max(np.abs(ks-t["k_rot"]*sc[1])*valid))
    assert max(errors.values())<3e-5,errors
    return errors


def summarize(notes,curves):
    grp=defaultdict(list)
    for r in notes:grp[r["lang"],r["condition"],r["phase_slot"]].append(r)
    metrics=("native_raw_mean_gap","native_raw_logsumexp_gap","native_masked_logsumexp_gap",
             "raw_all_zero_relative_phase_mean_gap","raw_all_zero_relative_phase_logsumexp_gap",
             "earlier_owner_equal_mean_gap","earlier_owner_equal_logsumexp_gap",
             "rival_equal_mean_gap","rival_equal_logsumexp_gap","midpoint_equal_mean_gap","midpoint_equal_logsumexp_gap")
    result=[]
    for (lang,cond,slot),v in sorted(grp.items()):
        for metric in metrics:
            x=np.array([r[metric] for r in v if r[metric] is not None],float)
            result.append(dict(lang=lang,condition=cond,phase_slot=slot,score=metric,n=len(x),
                               genuine_visible_competitions=sum(r["genuine_visible_competition"] for r in v),
                               mean=float(x.mean()) if len(x) else None,median=float(np.median(x)) if len(x) else None,
                               owner_wins=int((x>0).sum()),rival_wins=int((x<0).sum()),ties=int((x==0).sum())))
        if all(r["genuine_visible_competition"] for r in v):
            for anchor in ("earlier_owner","rival","midpoint"):
                nat=np.array([r["native_raw_logsumexp_gap"] for r in v])
                align=np.array([r[anchor+"_equal_logsumexp_gap"] for r in v])
                result.append(dict(lang=lang,condition=cond,phase_slot=slot,score=anchor+"_equal_minus_native_lse",
                                   n=len(nat),genuine_visible_competitions=len(nat),
                                   mean=float((align-nat).mean()),median=float(np.median(align-nat)),
                                   owner_wins=int(np.sum((nat<0)&(align>0))),rival_wins=int(np.sum((nat>0)&(align<0))),ties=None))
    g=defaultdict(list)
    for r in curves:g[r["lang"],r["condition"],r["phase_slot"],r["common_name_end_lag"]].append(r)
    lag=[]
    for (l,c,s,a),rows in sorted(g.items()):
        lag.append(dict(lang=l,condition=c,phase_slot=s,common_name_end_lag=a,n=len(rows),
                        **{k:float(np.mean([r[k] for r in rows])) for k in ("owner_mean_raw_score","rival_mean_raw_score",
                            "equal_mean_gap","equal_logsumexp_gap","owner_raw_at_common_minus_native","rival_raw_at_common_minus_native")},
                        owner_lse_wins=sum(r["equal_logsumexp_gap"]>0 for r in rows),
                        rival_lse_wins=sum(r["equal_logsumexp_gap"]<0 for r in rows)))
    return result,lag


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--prior-attention",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--threads",type=int,default=6)
    a=p.parse_args()
    cfg=json.loads((a.assets/"config.json").read_text())
    rows=[r for r in json.loads(a.inputs.read_text()) if r["condition"] in ("A","C")]
    rows.sort(key=lambda r:(r["note_id"],r["target_slot"]))
    assert len(rows)==256
    for r,peer in zip(rows[::2],rows[1::2]):
        assert r["note_id"]==peer["note_id"] and r["target_slot"]==0 and peer["target_slot"]==1
        assert r["mentions"]==peer["mentions"] and r["key_positions"]==peer["key_positions"]
        assert r["ids"][:r["key_positions"][-1]+1]==peer["ids"][:r["key_positions"][-1]+1]
    archive={}
    if a.prior_attention:
        with a.prior_attention.open(encoding="utf-8",newline="") as f:
            archive={(r["note_id"],int(r["slot"])):r for r in csv.DictReader(f)}
    a.out.mkdir(parents=True,exist_ok=True)
    probe=[];tok=[];curves=[];vec=[];audit={};duplicates={}
    opt=ort.SessionOptions();opt.intra_op_num_threads=a.threads;opt.enable_cpu_mem_arena=False;opt.enable_mem_pattern=False
    assert a.batch%2==0
    with tempfile.TemporaryDirectory(prefix="qk-l10-") as tmp:
        graph_path=Path(tmp)/"prefix.onnx"
        print("Building truncated L10H3 graph",flush=True)
        manifest,gamma=graph(a.assets/"model.onnx",graph_path,cfg)
        gc.collect()
        print("Loading truncated L10H3 graph",flush=True)
        sess=ort.InferenceSession(str(graph_path),sess_options=opt,providers=["CPUExecutionProvider"]);graph_path.unlink()
        theta=manifest["rope_theta"];scale=np.prod(manifest["scale_factors"])
        taps=manifest["taps"]
        for pos in range(0,len(rows),a.batch):
            rr=rows[pos:pos+a.batch]
            t=dict(zip(taps,sess.run(list(taps.values()),inputs(sess,cfg,rr))))
            for k,v in scalar_check(t,rr,cfg,manifest,gamma).items():audit[k]=max(audit.get(k,0),v)
            for i,r in enumerate(rr):
                obs=list(record(probe,tok,curves,archive,r,i,t,theta,scale))
                for rid,slot,q,ko,kr,lo,lr in obs:
                    key=r["note_id"],slot
                    both=(q,ko,kr,lo,lr)
                    old=duplicates.get(key)
                    if old is not None:
                        for x,y in zip(old,both):np.testing.assert_array_equal(x,y)
                    else:
                        duplicates[key]=both
                        vec.append((r["note_id"],slot,*both))
            print("Recorded",pos+len(rr),"/",len(rows),flush=True)
    del sess
    gc.collect()
    # Report one row per note/source phase, not two correlated output queries.
    unique=[r for r in probe if r["query_slot"]==0]
    vids={r["id"] for r in unique}
    clean_tok=[r for r in tok if r["id"] in vids]
    clean_curves=[r for r in curves if r["id"] in vids]
    summary,lag=summarize(unique,clean_curves)
    assert len(unique)==256 and len(vec)==256
    csv_write(a.out/"per_note_phase.csv",unique)
    csv_write(a.out/"per_name_subword.csv",clean_tok)
    csv_write(a.out/"lag_kernel.csv",lag)
    csv_write(a.out/"summaries.csv",summary)
    # Pad exported BG/EN name vectors to the largest correctly audited subword count.
    maxsub=max(len(v[3]) for v in vec);dd=cfg["head_dim"]
    ko=np.full((len(vec),maxsub,dd),np.nan,np.float32);kr=ko.copy()
    lo=np.full((len(vec),maxsub),999,np.int64);lr=lo.copy()
    for i,(name,slot,q,vo,vr,ao,ar) in enumerate(vec):
        ko[i,:len(vo)]=vo;kr[i,:len(vr)]=vr; lo[i,:len(ao)]=ao;lr[i,:len(ar)]=ar
    np.savez_compressed(a.out/"pre_rope_vectors.npz",note_id=[v[0] for v in vec],slot=[v[1] for v in vec],
                        q=np.asarray([v[2] for v in vec]),k_owner=ko,k_rival=kr,lag_owner=lo,lag_rival=lr)
    payload=dict(n_notes=len(rows)//2,n_query_prompts=len(rows),n_unique_note_phase_rows=len(unique),
                 graph=manifest,audit=dict(**audit,native_relative_score_max_error=max(r["real_relative_reconstruction_max_error"] for r in unique),
                 archive_attention_max_error=max((r["archive_attention_mass_max_error"] for r in unique
                                                     if r["archive_attention_mass_max_error"] is not None),default=None),
                 paired_query_pre_rope_replication_exact=True),
                 notes="A focal rival is causally invisible; its raw scores and hypothetical equal-offset comparisons were not native competition. Holding pre-RoPE Q/K fixed changes only final relative rotary angle and preserves any position effects already encoded by earlier layers.",
                 summary=summary,common_lag_anchors=COMMON)
    (a.out/"summary.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
    print("QK done",flush=True)


if __name__=="__main__":
    main()
