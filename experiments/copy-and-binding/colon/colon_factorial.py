"""Original 8-pair Gemma colon-relay blocks and reciprocal residual interventions."""
import argparse
import csv
import gc
import itertools
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from tokenizers import Tokenizer

EDGE_LAYERS=tuple(range(11,18))
RESID_LAYERS=(13,14,15)
EARLY=(11,12)
LATE=(12,13,14,15)


def vi(name,dtype,shape):
    return helper.make_tensor_value_info(name,dtype,shape)


def graph(source,destination,cfg):
    m=onnx.load(str(source),load_external_data=False)
    g=m.graph; n=g.node; h=cfg["hidden_size"]; audit={}
    g.initializer.append(numpy_helper.from_array(np.array(-np.inf,np.float32),"colon_neg_inf"))
    for layer in EDGE_LAYERS:
        lookup=[(i,x) for i,x in enumerate(n) if x.name.startswith(f"/model/layers.{layer}/self_attn/") and x.op_type=="Softmax"]
        assert len(lookup)==1
        i,node=lookup[0]
        axis=next(helper.get_attribute_value(a) for a in node.attribute if a.name=="axis")
        assert axis in (-1,3)
        score=node.input[0]; new=f"score_masked_{layer}"; node.input[0]=new
        n.insert(i,helper.make_node("Where",[f"block_{layer}","colon_neg_inf",score],[new],name=f"ColonBlockAtL{layer}"))
        g.input.append(vi(f"block_{layer}",TensorProto.BOOL,["b","h","q","k"]))
        audit[str(layer)]={"softmax_axis":axis,"score_source":score,"probabilities":node.output[0]}
    resid_taps={}
    for layer in RESID_LAYERS:
        norm=[x for x in n if x.name==f"/model/layers.{layer}/input_layernorm/Cast"]
        assert len(norm)==1
        raw=norm[0].input[0]
        assert raw==f"/model/layers.{layer-1}/Add_1_output_0"
        sites=[]
        for i,node in enumerate(n):
            for j,k in enumerate(node.input):
                if k==raw and node.op_type!="Shape":
                    assert node.name.startswith(f"/model/layers.{layer}/")
                    sites.append((i,node.name))
                    node.input[j]=f"replaced_{layer}"
        assert sites
        n.insert(sites[0][0],helper.make_node("Where",[f"replace_{layer}",f"value_{layer}",raw],[f"replaced_{layer}"],
                                           name=f"ReplaceOneResidPreAtL{layer}"))
        for k,dtype,shape in [(f"replace_{layer}",TensorProto.BOOL,["b","t",1]),
                              (f"value_{layer}",TensorProto.FLOAT,["b",1,h])]:
            g.input.append(vi(k,dtype,shape))
        resid_taps[layer]=raw
        audit[str(layer)]["resid_consumers"]=[v for _,v in sites]
    head=n[-1]
    assert head.name=="/lm_head/MatMul" and head.output[0]=="logits"
    orig=head.input[0]; head.input[0]="last_hidden_colon"
    n.insert(len(n)-1, helper.make_node("GatherND",[orig,"last_indices"],[head.input[0]],name="SelectColonExperimentAnswer"))
    g.input.append(vi("last_indices",TensorProto.INT64,["b",2]))
    del g.output[:]
    g.output.append(vi("logits",TensorProto.FLOAT,["b",cfg["vocab_size"]]))
    for layer in EDGE_LAYERS:
        g.output.append(vi(audit[str(layer)]["probabilities"],TensorProto.FLOAT,["b","h","q","k"]))
    for layer,k in resid_taps.items():
        g.output.append(vi(k,TensorProto.FLOAT,["b","t",h]))
        g.output.append(vi(f"replaced_{layer}",TensorProto.FLOAT,["b","t",h]))
    onnx.save(m,str(destination))
    return audit,resid_taps


def batch_input(sess,cfg,inputs):
    b=len(inputs); width=max(map(len,inputs))
    seq=np.full((b,width),cfg["pad_token_id"],np.int64); mask=np.zeros_like(seq); pos=np.zeros_like(seq)
    sizes=np.array(list(map(len,inputs)))
    for i,x in enumerate(inputs):
        seq[i,:len(x)]=x; mask[i,:len(x)]=1;pos[i,:len(x)]=np.arange(len(x))
    valid={x.name for x in sess.get_inputs()}
    base=dict(input_ids=seq,attention_mask=mask,position_ids=pos,last_indices=np.column_stack([np.arange(b),sizes-1]))
    for name in valid:
        if name.startswith("past_key_values."):
            base[name]=np.zeros((b,cfg["num_key_value_heads"],0,cfg["head_dim"]),np.float32)
    return {k:v for k,v in base.items() if k in valid}


def new_run(sess,cfg,inputs,roles,audit,resid_taps,bsize):
    n=len(inputs)
    batches=[(slice(i,min(i+bsize,n)),batch_input(sess,cfg,inputs[i:i+bsize])) for i in range(0,n,bsize)]
    heads=cfg["num_attention_heads"]; hidden=cfg["hidden_size"]
    def evaluate(edges=(),patch=None,capture=False,verify=True):
        logits=[]; captured={l:[] for l in RESID_LAYERS}; max_sum=0.; at_zero=0
        for sl,base in batches:
            b,w=base["input_ids"].shape; i=np.arange(b)
            feed=dict(base)
            for layer in EDGE_LAYERS:
                feed[f"block_{layer}"]=np.zeros((b,heads,w,w),bool)
            for layer,q,k in edges:
                qv,kv=roles[q][sl],roles[k][sl]
                assert np.all(qv>=kv)
                feed[f"block_{layer}"][i[:,None],np.arange(heads)[None,:],qv[:,None],kv[:,None]]=True
            for layer in RESID_LAYERS:
                feed[f"replace_{layer}"]=np.zeros((b,w,1),bool)
                feed[f"value_{layer}"]=np.zeros((b,1,hidden),np.float32)
            if patch is not None:
                layer,role,vals=patch
                feed[f"replace_{layer}"][i,roles[role][sl],0]=True
                feed[f"value_{layer}"][:,0,:]=vals[sl]
            edge_taps=sorted({l for l,_,_ in edges}) if verify else []
            read=["logits"]+[audit[str(l)]["probabilities"] for l in edge_taps]
            if capture:
                read += [resid_taps[l] for l in RESID_LAYERS]
            if patch is not None and verify:
                l=patch[0]
                read += [resid_taps[l],f"replaced_{l}"]
            got=dict(zip(read,sess.run(read,feed)))
            logits.append(got["logits"][:,[236812,236832]])
            for layer in edge_taps:
                p=got[audit[str(layer)]["probabilities"]]
                blocked=feed[f"block_{layer}"]
                assert p.shape==blocked.shape and np.isfinite(p).all()
                assert np.all(p[blocked]==0)
                at_zero+=int(blocked.sum())
                mx=float(np.max(np.abs(p.sum(axis=-1)-1)*base["attention_mask"][:,None,:]))
                assert mx<5e-6
                max_sum=max(max_sum,mx)
            if capture:
                for layer in RESID_LAYERS:
                    x=got[resid_taps[layer]]
                    captured[layer].append({pos:x[i,roles[pos][sl]] for pos in ("colon","answer","label")})
            if patch is not None and verify:
                l=patch[0]
                np.testing.assert_array_equal(got[f"replaced_{l}"],
                    np.where(feed[f"replace_{l}"],feed[f"value_{l}"],got[resid_taps[l]]))
        return np.concatenate(logits),{l:{p:np.concatenate([x[p] for x in v]) for p in v[0]}
                                     for l,v in captured.items() if v}, {"n_zero_probabilities":at_zero,
                                                                         "max_attention_row_sum_error":max_sum}
    return evaluate


def write_csv(p,rows):
    cols=list(dict.fromkeys(k for r in rows for k in r))
    with p.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=cols); writer.writeheader(); writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,default=5)
    p.add_argument("--batch-size",type=int,default=8)
    a=p.parse_args()
    assert a.batch_size>0
    with zipfile.ZipFile(a.archive) as z:
        cases=json.loads(z.read("raw_patch_results.json"))["languages"]["en"]["rows"]
    assert len(cases)==8 and all(c["greedy_both_correct"] for c in cases)
    cfg=json.loads((a.assets/"config.json").read_text())
    tok=Tokenizer.from_file(str(a.assets/"tokenizer.json"))
    inputs=[x for c in cases for x in c["input_ids"]]; idx=np.arange(len(inputs)); peer=idx^1
    digit=np.array([c["digit_position"] for c in cases for _ in range(2)])
    answer=np.array(list(map(len,inputs)))-1
    assert all(tok.decode([x[i-1]])==":" and tok.decode([x[i-2]]).strip()=="Duration" for x,i in zip(inputs,answer))
    roles=dict(digit=digit,unit=digit+1,answer=answer,colon=answer-1,label=answer-2)
    for c in cases:
        assert len(c["input_ids"][0])==len(c["input_ids"][1])
        assert [i for i,(x,y) in enumerate(zip(*c["input_ids"])) if x!=y]==[c["digit_position"]]
        assert set(c["choice_tokens"])=={236812,236832}
    amounts=np.array([v for c in cases for v in c["amounts"]])
    assert tok.decode([236812])=="4" and tok.decode([236832])=="7"
    favored=(amounts==7).astype(int)
    def margin(logits):
        return logits[idx,favored]-logits[idx,1-favored]
    blocks=dict(D=tuple((l,"answer","digit") for l in EARLY),
                A=tuple((l,"colon","digit") for l in EARLY),
                B=tuple((l,"answer","colon") for l in LATE))
    fac={}
    for bits in itertools.product((0,1),repeat=3):
        name="".join(k for k,b in zip(blocks,bits) if b) or "clean"
        fac[name]=sum((blocks[k] for k,b in zip(blocks,bits) if b),())
    escan={**fac}
    for l in range(11,18):
        for direct,nm in (((),""),(blocks["D"],"D+")):
            escan[f"{nm}colon_to_answer_L{l}"]=direct+((l,"answer","colon"),)
    for role in ("label","unit"):
        for direct,nm in (((),""),(blocks["D"],"D+")):
            escan[f"{nm}{role}_to_answer_L12-15"]=direct+tuple((l,"answer",role) for l in LATE)
    escan["D+colon_to_answer_L12-17"]=blocks["D"]+tuple((l,"answer","colon") for l in range(12,18))
    options=ort.SessionOptions(); options.intra_op_num_threads=a.threads
    options.enable_cpu_mem_arena=False; options.enable_mem_pattern=False
    out=[]; trial=[]; margins={}; residual_summary=[]; residual_rows=[]
    print("Preparing graph",flush=True)
    with tempfile.TemporaryDirectory(prefix="colon-factorial-") as tmp:
        path=Path(tmp)/"colon.onnx"; audit,taps=graph(a.assets/"model.onnx",path,cfg); gc.collect()
        print("Loading ONNX",flush=True)
        sess=ort.InferenceSession(str(path),sess_options=options,providers=["CPUExecutionProvider"]); path.unlink()
        run=new_run(sess,cfg,inputs,roles,audit,taps,a.batch_size)
        clean,clean_resid,_=run(capture=True)
        true_margin=margin(clean)
        reference=np.array([v for c in cases for v in c["clean_correct_minus_rival"]])
        error=float(np.max(np.abs(true_margin-reference)))
        assert error<1e-4 and np.all(true_margin>0),error
        span=true_margin+true_margin[peer]
        for name,ed in escan.items():
            output,_,checks=run(edges=ed)
            z=margin(output); margins[name]=z
            if name=="clean":
                np.testing.assert_array_equal(clean,output)
            row={"condition":name,"mean_correct_margin":float(z.mean()),"n_flips":int(np.sum(z<0)),
                 "remaining_paired_separation_fraction":float(z.sum()/true_margin.sum()),
                 "reduction_in_paired_separation_fraction":float(1-z.sum()/true_margin.sum()),
                 "mean_correct_margin_true_4":float(z[amounts==4].mean()),"mean_correct_margin_true_7":float(z[amounts==7].mean()),
                 "flips_true_4":int(np.sum(z[amounts==4]<0)),"flips_true_7":int(np.sum(z[amounts==7]<0)),**checks}
            out.append(row)
            for i in idx:
                trial.append({"condition":name,"case_id":cases[i//2]["case_id"],"true_amount":int(amounts[i]),
                              "correct_margin":float(z[i]),"clean_correct_margin":float(true_margin[i]),"flipped":bool(z[i]<0)})
            print(name,round(row["mean_correct_margin"],3),row["n_flips"],flush=True)
        d_logits,d_resid,_=run(edges=blocks["D"],capture=True)
        np.testing.assert_array_equal(margin(d_logits),margins["D"])
        db_logits,db_resid,_=run(edges=fac["DB"],capture=True)
        np.testing.assert_array_equal(margin(db_logits),margins["DB"])
        for layer in RESID_LAYERS:
            np.testing.assert_array_equal(d_resid[layer]["colon"],db_resid[layer]["colon"])
        # Receiver and its same-run controls retain identical edge conditions.
        # Both clean and direct-blocked donors are sampled from their corresponding branch.
        for layer in RESID_LAYERS:
            identity,_,_=run(patch=(layer,"colon",clean_resid[layer]["colon"]))
            np.testing.assert_array_equal(identity,clean)
            for role in ("colon","answer","label"):
                for baseline,branches in (("clean",clean_resid),("D",d_resid),("DB",db_resid)):
                    if baseline=="DB" and role!="colon":
                        continue
                    out_logits,_,checks=run(edges=fac[baseline],patch=(layer,role,branches[layer][role][peer]))
                    after=margin(out_logits); before=margins[baseline]
                    shift=before-after
                    rec=shift/span
                    item={"layer":layer,"role":role,"background":baseline,
                          "mean_donor_shift":float(shift.mean()),"median_recovery":float(np.median(rec)),
                          "pooled_recovery_clean_to_donor":float(shift.sum()/span.sum()),
                          "cross_to_donor":int(np.sum((before>0)&(after<0))),
                          "ends_donor_preferred":int(np.sum(after<0)),**checks}
                    residual_summary.append(item)
                    for i in idx:
                        residual_rows.append({"layer":layer,"role":role,"background":baseline,"case_id":cases[i//2]["case_id"],
                                              "recipient_amount":int(amounts[i]),"donor_amount":int(amounts[peer[i]]),
                                              "before_correct_margin":float(before[i]),"after_correct_margin":float(after[i]),
                                              "donor_shift":float(shift[i]),"recovery":float(rec[i])})
                    print("residual",layer,role,baseline,round(item["mean_donor_shift"],3),
                          round(item["pooled_recovery_clean_to_donor"],3),item["cross_to_donor"],flush=True)
    contrasts=[]
    # Change in signed paired separation when the named block is added.
    # This sign convention retains 4/7 asymmetry at the single-arm level.
    for block,base in (("A","clean"),("B","clean"),("A","D"),("B","D"),
                       ("B","A"),("A","B"),("B","DA"),("A","DB")):
        name="".join(k for k in "DAB" if k in block+("" if base=="clean" else base))
        loss=margins[base]-margins[name]
        contrasts.append(dict(added=block,background=base,condition=name,mean_loss=float(loss.mean()),
                              lost_clean_separation_fraction=float(loss.sum()/true_margin.sum())))
    a.out.mkdir(parents=True,exist_ok=True)
    write_csv(a.out/"edge_conditions.csv",out);write_csv(a.out/"edge_per_arm.csv",trial)
    write_csv(a.out/"residual_conditions.csv",residual_summary);write_csv(a.out/"residual_per_arm.csv",residual_rows)
    payload={"edge_groups":{k:list(v) for k,v in blocks.items()},"zero_based":True,"n_pairs":len(cases),
             "baseline_reproduction_max_error":error,"clean_and_colon_resid_identity_exact":True,
             "graph_audit":audit,
             "recovery_denominator":"clean recipient margin + clean reciprocal donor margin per arm",
             "edge_paired_separation":"sum of true-oriented 4-vs-7 margins, divided by its clean sum",
             "edge_conditions":out,
             "factorial_conditional_effects":contrasts,"residual_conditions":residual_summary}
    tmp_path=a.out/"summary.json.tmp"
    tmp_path.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
    tmp_path.rename(a.out/"summary.json")


if __name__=="__main__":
    main()
