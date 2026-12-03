"""Reciprocal answer-position attention head output sufficiency interventions.

Swap only contiguous head slices immediately before o_proj. Other heads and
token positions retain the recipient activation. This does not isolate a
source QK/OV edge, test necessity, or recover the intervened full-text answer.
"""
import argparse
import csv
import gc
import itertools
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort

LAYERS = (11, 12)


def tensor(name, dtype, shape):
    return helper.make_tensor_value_info(name,dtype,shape)


def graph_for_interventions(source, destination, config):
    m = onnx.load(str(source),load_external_data=False)
    g = m.graph
    head = g.node[-1]
    if head.name != "/lm_head/MatMul" or head.output[0] != "logits":
        raise RuntimeError("Unexpected language-model output projection")
    head_in = head.input[0]
    head.input[0] = "answer_hidden"
    g.node.insert(len(g.node)-1, helper.make_node("GatherND",[head_in,"last_indices"],["answer_hidden"],
                                                name="GatherAnswerPosition"))
    g.input.append(tensor("last_indices",TensorProto.INT64,["batch",2]))
    del g.output[:]
    g.output.append(tensor("logits",TensorProto.FLOAT,["batch",config["vocab_size"]]))
    q_heads = config["num_attention_heads"]
    head_dim = config["head_dim"]
    d = q_heads*head_dim
    audit = {}
    hooks = {}
    for layer in LAYERS:
        lookup = [(i,n) for i,n in enumerate(g.node) if n.name == f"/model/layers.{layer}/self_attn/o_proj/MatMul"]
        if len(lookup) != 1:
            raise RuntimeError(f"Expected one o_proj MatMul for layer {layer}, got {len(lookup)}")
        i,node = lookup[0]
        origin = node.input[0]
        parents = {name:n for n in g.node for name in n.output}
        flatten = parents[origin]
        if flatten.op_type != "Reshape":
            raise RuntimeError(f"L{layer}: unexpected o_proj input {flatten.op_type}")
        order = parents[flatten.input[0]]
        perm = next((list(a.ints) for a in order.attribute if a.name=="perm"), [])
        if order.op_type != "Transpose" or perm != [0,2,1,3]:
            raise RuntimeError(f"L{layer}: expected head-major[B,H,T,D] -> [B,T,H,D]; got {order.op_type} {perm}")
        aggregate = parents[order.input[0]]
        if aggregate.op_type != "MatMul":
            raise RuntimeError(f"L{layer}: expected attention weights @ values, got {aggregate.op_type}")
        target = parents[flatten.input[1]]
        if target.op_type != "Concat" or len(target.input) != 3:
            raise RuntimeError(f"L{layer}: unexpected reshape shape builder {target.op_type}")
        last_shape = parents[target.input[-1]]
        last_shape_value = next((onnx.numpy_helper.to_array(a.t).tolist() for a in last_shape.attribute
                                 if a.type==onnx.AttributeProto.TENSOR), None)
        if last_shape.op_type != "Constant" or last_shape_value not in ([-1],[d]):
            raise RuntimeError(f"L{layer}: expected shape [B,T,H*D], got {last_shape_value}")
        weights = next(w for w in g.initializer if w.name == node.input[1])
        if list(weights.dims) != [d,config["hidden_size"]]:
            raise RuntimeError(f"Unexpected o_proj shape {list(weights.dims)}")
        audit[str(layer)] = {"weighted_value_matmul":aggregate.name,"transpose":order.name,
                             "transpose_perm":perm,"transpose_output_order":"B,T,H,D","flatten":flatten.name,
                             "reshape_shape_input":flatten.input[1],"reshape_last_axis_constant":last_shape_value,"o_proj":node.name,
                             "o_proj_shape":list(weights.dims),"heads":q_heads,"head_dim":head_dim}
        replacement=f"patched_heads_{layer}"
        node.input[0]=replacement
        g.node.insert(i,helper.make_node("Where",[f"enable_heads_{layer}",f"heads_value_{layer}",origin],
                                        [replacement],name=f"HeadSlicesAtAnswerL{layer}"))
        g.input.append(tensor(f"enable_heads_{layer}",TensorProto.BOOL,["batch","tokens",d]))
        g.input.append(tensor(f"heads_value_{layer}",TensorProto.FLOAT,["batch",1,d]))
        for output in (origin,replacement):
            g.output.append(tensor(output,TensorProto.FLOAT,["batch","tokens",d]))
        hooks[layer]=(origin,replacement)
    onnx.save(m,str(destination))
    return hooks,audit


class Runner:
    def __init__(self, sess, config, inputs, hooks):
        self.sess = sess
        self.hooks = hooks
        self.batch = len(inputs)
        self.width = max(map(len,inputs))
        self.q_heads = config["num_attention_heads"]
        self.head_dim = config["head_dim"]
        self.d = self.q_heads*self.head_dim
        self.idx = np.arange(self.batch,dtype=np.int64)
        self.last = np.array([len(row)-1 for row in inputs],dtype=np.int64)
        names = {x.name for x in sess.get_inputs()}
        shape = (self.batch,self.width)
        seq = np.full(shape,config["pad_token_id"],np.int64)
        attn, pos = np.zeros_like(seq), np.zeros_like(seq)
        for i,row in enumerate(inputs):
            seq[i,:len(row)] = row
            attn[i,:len(row)] = 1
            pos[i,:len(row)] = np.arange(len(row))
        cache = {k:np.zeros((self.batch,config["num_key_value_heads"],0,self.head_dim),np.float32)
                 for k in names if k.startswith("past_key_values.")}
        feed = {"input_ids":seq,"attention_mask":attn,"position_ids":pos,
                "last_indices":np.stack([self.idx,self.last],axis=1),**cache}
        self.base = {k:v for k,v in feed.items() if k in names}

    def run(self, patches=None, capture=False, verify=False):
        patches = patches or {}
        feed = self.base.copy()
        layer_masks = {}
        for layer in self.hooks:
            enable = np.zeros((self.batch,self.width,self.d),bool)
            vals = np.zeros((self.batch,1,self.d),np.float32)
            if layer in patches:
                heads,source = patches[layer]
                if source.shape != (self.batch,self.d):
                    raise ValueError(f"Invalid source at L{layer}: {source.shape}")
                vals[:,0,:] = source
                for h in heads:
                    if not 0 <= h < self.q_heads:
                        raise ValueError(f"Invalid head {h}")
                    enable[self.idx,self.last,h*self.head_dim:(h+1)*self.head_dim] = True
            layer_masks[layer]=(enable,vals)
            feed[f'heads_value_{layer}']=vals
            feed[f'enable_heads_{layer}']=enable
        requested=["logits"]
        for layer in self.hooks:
            if verify:
                requested.extend(self.hooks[layer])
            elif capture:
                requested.append(self.hooks[layer][0])
        vals=self.sess.run(requested, feed)
        got=dict(zip(requested,vals))
        if verify:
            for layer,(original,pushed) in self.hooks.items():
                enable,source = layer_masks[layer]
                expected=np.where(enable,source,got[original])
                np.testing.assert_array_equal(got[pushed],expected)
                np.testing.assert_array_equal(got[pushed][~enable],got[original][~enable])
        tapped={layer:got[names[0]][self.idx,self.last] for layer,names in self.hooks.items()} if capture else {}
        return got["logits"],tapped


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path,required=True)
    parser.add_argument("--pairs",type=Path,required=True)
    parser.add_argument("--out-dir",type=Path,required=True)
    parser.add_argument("--threads",type=int,default=5)
    parser.add_argument("--all-subsets",action="store_true",help="also test 2-head and 3-head joint donor patches")
    parser.add_argument("--wait-for",type=Path,help="abort without loading model until this marker exists")
    a=parser.parse_args()
    if a.wait_for and not a.wait_for.is_file():
        parser.error(f"Wait marker absent: {a.wait_for}")
    cfg=json.loads((a.assets/"config.json").read_text())
    rows=json.loads(a.pairs.read_text())["languages"]["en"]["rows"]
    if len(rows) != 8 or not all(r["greedy_both_correct"] for r in rows):
        raise ValueError("Expected the eight prior behaviorally eligible English reciprocal pairs")
    inputs=[x for r in rows for x in r["input_ids"]]
    digit_positions = np.repeat([r["digit_position"] for r in rows],2)
    if not all({*r["amounts"]} == {4,7} and len(r["input_ids"][0]) == len(r["input_ids"][1]) for r in rows):
        raise ValueError("Expected length-aligned 4/7 trials")
    for r in rows:
        differing=[i for i,(s,t) in enumerate(zip(*r["input_ids"])) if s!=t]
        if differing != [r["digit_position"]]:
            raise ValueError(f"Unexpected differing prompt tokens: {differing}")
    idx = np.arange(len(inputs))
    peer = idx ^ 1
    choices=np.array([r["choice_tokens"] for r in rows])
    candidate=choices[idx//2,idx%2]
    donor_candidate=candidate[peer]
    old = np.array([x for r in rows for x in r["clean_correct_minus_rival"]])
    options=ort.SessionOptions()
    options.intra_op_num_threads=a.threads
    with tempfile.TemporaryDirectory(prefix="gemma-answer-heads-") as tmp:
        graph=Path(tmp)/"answer-heads.onnx"
        hooks,layout=graph_for_interventions(a.assets/"model.onnx",graph,cfg)
        gc.collect()
        print("Verified ONNX head layout",layout,flush=True)
        sess=ort.InferenceSession(str(graph),sess_options=options,providers=["CPUExecutionProvider"])
        graph.unlink()
        runner=Runner(sess,cfg,inputs,hooks)
        clean,acts=runner.run(capture=True,verify=True)
        rm = clean[idx,candidate]-clean[idx,donor_candidate]
        prior_error = float(np.max(np.abs(rm-old)))
        if min(rm)<=0 or prior_error>=1e-3:
            raise RuntimeError(f"Clean margin eligibility or prior baseline reproduction failed: min={min(rm)}, delta={prior_error}")
        span=rm+rm[peer]
        self_check={}
        interventions=[]
        trials=[]
        all_heads=tuple(range(runner.q_heads))
        sizes = tuple(range(1,runner.q_heads+1)) if a.all_subsets else (1,runner.q_heads)
        for layer in LAYERS:
            identity,_=runner.run({layer:(all_heads,acts[layer])},verify=True)
            err=float(np.max(np.abs(identity-clean)))
            self_check[str(layer)]=err
            if err >= 1e-4:
                raise RuntimeError(f"Same-activation replacement changed output at L{layer}: {err}")
            for n in sizes:
                for heads in itertools.combinations(all_heads,n):
                    changed,_=runner.run({layer:(heads,acts[layer][peer])},verify=True)
                    contrast=changed[idx,donor_candidate]-changed[idx,candidate]
                    shift=contrast+rm
                    recovery=shift/span
                    rows_out=[]
                    for i in idx:
                        r=rows[i//2]
                        row=dict(case_id=r["case_id"],layer=layer,heads="+".join(map(str,heads)),
                                 receiver_amount=r["amounts"][i%2],donor_amount=r["amounts"][1-i%2],
                                 donor_token=int(donor_candidate[i]),recipient_token=int(candidate[i]),
                                 answer_position=int(runner.last[i]),digit_position=int(digit_positions[i]),
                                 clean_donor_minus_recipient=float(-rm[i]),
                                 patched_donor_minus_recipient=float(contrast[i]),donor_contrast_shift=float(shift[i]),
                                 signed_recovery=float(recovery[i]),flipped=bool(contrast[i]>0))
                        rows_out.append(row)
                    trials.extend(rows_out)
                    out=dict(layer=layer,heads=list(heads),n=len(idx),positive_shifts=int(np.sum(shift>0)),
                             flips=int(np.sum(contrast>0)),signed_mean=float(np.mean(shift)),
                             signed_median=float(np.median(shift)),mean_recovery=float(np.mean(recovery)),
                             median_recovery=float(np.median(recovery)),pooled_recovery=float(np.sum(shift)/np.sum(span)),
                             both_directions_positive_pairs=int(np.sum(np.all(shift.reshape(-1,2)>0,axis=1))),
                             both_directions_flip_pairs=int(np.sum(np.all(contrast.reshape(-1,2)>0,axis=1))),
                             clean_answer_reproduction_max_error=prior_error)
                    interventions.append(out)
                    print(layer,heads,"shift",out["signed_mean"],"median recovery",out["median_recovery"],
                          "flips",out["flips"],flush=True)
    del runner, sess
    gc.collect()
    a.out_dir.mkdir(parents=True,exist_ok=True)
    result=dict(region="last unpadded input token at the first contrasting answer digit",
                recovery_definition="(patched donor-minus-recipient contrast minus clean recipient donor-minus-recipient contrast) / (clean recipient correct-minus-rival + clean donor correct-minus-rival)",
                languages=["en"],num_cases=len(rows),arms=len(idx),head_layout=layout,self_patch_logit_errors=self_check,
                prior_clean_margin_max_error=prior_error,interventions=interventions)
    body=json.dumps(result,indent=2,allow_nan=False)+"\n"
    (a.out_dir/"results.json").write_text(body)
    for filename,out in (("summary.csv",interventions),("trial_results.csv",trials)):
        with (a.out_dir/filename).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(out[0]))
            writer.writeheader();writer.writerows(out)
    marker = a.out_dir/"summary.json.tmp"
    marker.write_text(body)
    marker.rename(a.out_dir/"summary.json")


if __name__ == "__main__":
    main()
