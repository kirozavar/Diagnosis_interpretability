"""Cross-layer confirmation of answer-position head-output sufficiency."""
import argparse
import csv
import gc
import json
from pathlib import Path
import tempfile

import numpy as np
import onnxruntime as ort

from head_sufficiency import Runner, graph_for_interventions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path,required=True)
    parser.add_argument("--pairs",type=Path,required=True)
    parser.add_argument("--out-dir",type=Path,required=True)
    parser.add_argument("--wait-for",type=Path)
    parser.add_argument("--threads",type=int,default=5)
    a=parser.parse_args()
    if a.wait_for and not a.wait_for.is_file():
        parser.error(f"Wait marker absent: {a.wait_for}")
    cfg=json.loads((a.assets/"config.json").read_text())
    rows=json.loads(a.pairs.read_text())["languages"]["en"]["rows"]
    assert len(rows)==8 and all(r["greedy_both_correct"] for r in rows)
    inputs=[x for r in rows for x in r["input_ids"]]
    for r in rows:
        assert set(r["amounts"])=={4,7} and len(r["input_ids"][0])==len(r["input_ids"][1])
        assert [i for i,(x,y) in enumerate(zip(*r["input_ids"])) if x!=y]==[r["digit_position"]]
    idx=np.arange(len(inputs)); peer=idx^1
    choices=np.array([r["choice_tokens"] for r in rows])
    recipient=choices[idx//2,idx%2]; donor=recipient[peer]
    old=np.array([x for r in rows for x in r["clean_correct_minus_rival"]])
    options=ort.SessionOptions()
    options.intra_op_num_threads=a.threads
    summaries={}
    trials=[]
    with tempfile.TemporaryDirectory(prefix="gemma-joint-heads-") as tmp:
        graph=Path(tmp)/"joint-heads.onnx"
        hooks,layout=graph_for_interventions(a.assets/"model.onnx",graph,cfg)
        gc.collect()
        sess=ort.InferenceSession(str(graph),sess_options=options,providers=["CPUExecutionProvider"])
        graph.unlink()
        runner=Runner(sess,cfg,inputs,hooks)
        clean,acts=runner.run(capture=True,verify=True)
        margin=clean[idx,recipient]-clean[idx,donor]
        baseline_error=float(np.max(np.abs(margin-old)))
        assert baseline_error<1e-3 and min(margin)>0
        all_heads=tuple(range(runner.q_heads))
        identity,_=runner.run({l:(all_heads,acts[l]) for l in hooks},verify=True)
        err=float(np.max(np.abs(clean-identity)))
        assert err<1e-4, err
        span=margin+margin[peer]
        conditions={
            "L11H2":{11:(2,)},
            "L12H1":{12:(1,)},
            "L11H2_L12H1":{11:(2,),12:(1,)},
            "L11H2H3_L12H1":{11:(2,3),12:(1,)},
            "all_heads_L11_L12":{11:all_heads,12:all_heads},
        }
        shifts={}
        for name, selections in conditions.items():
            patched,_=runner.run({l:(heads,acts[l][peer]) for l,heads in selections.items()},verify=True)
            contrast=patched[idx,donor]-patched[idx,recipient]
            shift=contrast+margin; shifts[name]=shift
            recovery=shift/span
            entry={"condition":name,"n":len(idx),"mean_shift":float(shift.mean()),"median_shift":float(np.median(shift)),
                 "median_recovery":float(np.median(recovery)),"mean_recovery":float(recovery.mean()),
                 "pooled_recovery":float(shift.sum()/span.sum()),"positive_shifts":int(np.sum(shift>0)),
                 "flip_arms":int(np.sum(contrast>0)),"both_directions_flip_pairs":int(np.sum(np.all(contrast.reshape(-1,2)>0,axis=1)))}
            if name=="L11H2_L12H1":
                nonadd=shift-shifts["L11H2"]-shifts["L12H1"]
                entry["mean_joint_minus_sum_of_single_shifts"]=float(nonadd.mean())
            summaries[name]=entry
            print(name,entry,flush=True)
            for i in idx:
                r=rows[i//2]
                trials.append(dict(condition=name,case_id=r["case_id"],recipient_amount=r["amounts"][i%2],
                                   donor_amount=r["amounts"][1-i%2],answer_position=int(runner.last[i]),
                                   clean_donor_minus_recipient=float(-margin[i]),patched_donor_minus_recipient=float(contrast[i]),
                                   donor_contrast_shift=float(shift[i]),signed_recovery=float(recovery[i]),flipped=bool(contrast[i]>0)))
    del runner,sess
    gc.collect()
    a.out_dir.mkdir(parents=True,exist_ok=True)
    for filename,out in (("summary.csv",list(summaries.values())),("trial_results.csv",trials)):
        fields=list(dict.fromkeys(k for r in out for k in r))
        with (a.out_dir/filename).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader();writer.writerows(out)
    result={"location":"final unpadded input token, before o_proj; all donor vectors measured in an unpatched donor run",
            "semantics":"At L12, unselected recipient heads can naturally respond to the L11 patch; they are not forcibly reset to clean.",
            "scope":"Eight synthetic English 4/7 pairs and two directional arms per pair.",
            "baseline_margin_max_error":baseline_error,"joint_self_patch_max_logit_error":err,
            "head_layout":layout,"conditions":list(summaries.values())}
    marker=a.out_dir/"summary.json.tmp"
    marker.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    marker.rename(a.out_dir/"summary.json")


if __name__=="__main__":
    main()
