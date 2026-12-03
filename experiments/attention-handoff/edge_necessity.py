"""Hard-mask causal attention edges for 8 clean, paired English duration prompts."""
import argparse
import csv
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from tokenizers import Tokenizer


LAYERS = (11, 12)


def graph(src, dst, vocab):
    model = onnx.load(str(src))
    nets = model.graph.node
    model.graph.initializer.append(numpy_helper.from_array(np.array(-np.inf, np.float32), "edge_neg_infinity"))
    producer = {out:n for n in nets for out in n.output}
    taps = {}
    manifest = []
    for layer in LAYERS:
        lookup = [(i, n) for i, n in enumerate(nets)
                  if n.name.startswith(f"/model/layers.{layer}/self_attn/") and n.op_type == "Softmax"]
        assert len(lookup) == 1, (layer, [n.name for _, n in lookup])
        index, node = lookup[0]
        attrs = {a.name:helper.get_attribute_value(a) for a in node.attribute}
        assert attrs.get("axis", -1) in (-1, 3), (node.name, attrs)
        old_score = node.input[0]
        score_node = producer[old_score]
        node.input[0] = f"edge_blocked_scores_{layer}"
        nets.insert(index, helper.make_node(
            "Where", [f"edge_block_{layer}", "edge_neg_infinity", old_score], [node.input[0]],
            name=f"BlockIndividualAttentionEdges_{layer}",
        ))
        model.graph.input.append(helper.make_tensor_value_info(
            f"edge_block_{layer}", TensorProto.BOOL, ["batch", "heads", "query_length", "key_length"],
        ))
        taps[layer] = node.output[0]
        manifest.append(dict(layer_zero_based=layer, softmax=node.name, softmax_axis=attrs.get("axis", -1),
                             original_score=old_score, original_score_op=score_node.op_type,
                             original_score_inputs=list(score_node.input), probabilities=taps[layer]))
    head = nets[-1]
    assert head.name == "/lm_head/MatMul" and head.output[0] == "logits"
    orig = head.input[0]
    head.input[0] = "chosen_last_hidden"
    nets.insert(len(nets)-1, helper.make_node(
        "GatherND", [orig, "last_indices"], [head.input[0]], name="SelectLastNonPaddingToken",
    ))
    model.graph.input.append(helper.make_tensor_value_info("last_indices", TensorProto.INT64, ["batch", 2]))
    del model.graph.output[:]
    model.graph.output.append(helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", vocab]))
    for layer, tap in taps.items():
        prob_consumers = [n for n in nets if tap in n.input]
        assert prob_consumers, tap
        manifest[LAYERS.index(layer)]["probability_consumers"] = [dict(name=n.name, op=n.op_type) for n in prob_consumers]
        model.graph.output.append(helper.make_tensor_value_info(
            tap, TensorProto.FLOAT, ["batch", "heads", "query_length", "key_length"],
        ))
    onnx.save(model, str(dst))
    return taps, manifest


def run_cases(session, cfg, inputs, taps):
    batch, width, heads = len(inputs), max(map(len,inputs)), cfg["num_attention_heads"]
    rows = np.arange(batch)
    seq = np.full((batch,width), cfg["pad_token_id"], np.int64)
    attention = np.zeros_like(seq)
    position = np.zeros_like(seq)
    lens = np.asarray(list(map(len,inputs)))
    for i, x in enumerate(inputs):
        seq[i,:len(x)] = x
        attention[i,:len(x)] = 1
        position[i,:len(x)] = np.arange(len(x))
    valid = {x.name for x in session.get_inputs()}
    base = dict(input_ids=seq, attention_mask=attention, position_ids=position,
                last_indices=np.column_stack([rows, lens-1]))
    for k in valid:
        if k.startswith("past_key_values."):
            base[k] = np.zeros((batch,cfg["num_key_value_heads"],0,cfg["head_dim"]),np.float32)
    base = {k:v for k,v in base.items() if k in valid}

    def evaluate(edges=(), with_prob=True):
        blocked = {layer:np.zeros((batch,heads,width,width),bool) for layer in LAYERS}
        for layer, heads_sel, query, key in edges:
            assert np.all((key >= 0) & (query < lens) & (key <= query)), (query, key)
            for head in heads_sel:
                blocked[layer][rows,head,query,key] = True
        read = ["logits"] + ([taps[l] for l in LAYERS] if with_prob else [])
        results = session.run(read,{**base, **{f"edge_block_{l}":blocked[l] for l in LAYERS}})
        if not with_prob:
            return results[0]
        probabilities = dict(zip(LAYERS, results[1:]))
        assertions = {}
        for layer, probs in probabilities.items():
            assert probs.shape == blocked[layer].shape, (layer, probs.shape, blocked[layer].shape)
            assert np.isfinite(probs).all()
            assert np.count_nonzero(probs[blocked[layer]]) == 0
            relevant = np.arange(width)[None,:] < lens[:,None]
            sums = probs.sum(axis=-1)
            err = float(np.max(np.abs(sums - 1.0)*relevant[:,None,:]))
            assert err < 5e-6, (layer, err)
            assertions[layer] = dict(n_blocked=int(blocked[layer].sum()),
                                     blocked_prob_absmax=float(np.abs(probs[blocked[layer]]).max(initial=0)),
                                     valid_query_row_sum_max_error=err)
        return results[0], probabilities, assertions
    return evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--previous", type=Path, default=Path("raw_patch_results.json"),
                        help="prior result JSON or Duration_Behavior_and_Patching.zip")
    parser.add_argument("--out", type=Path, default=Path("necessity"))
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--relay-offset", type=int, action="append", default=[])
    parser.add_argument("--relay-positions", type=Path,
                        help="JSON object of label -> {case_id: zero-based absolute token position}")
    parser.add_argument("--skip-heads", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.previous.suffix == ".zip":
        with zipfile.ZipFile(args.previous) as z:
            prev=json.loads(z.read("raw_patch_results.json"))
    else:
        prev=json.loads(args.previous.read_text())
    cases=prev["languages"]["en"]["rows"]
    assert len(cases)==8 and all(c["greedy_both_correct"] for c in cases)
    cfg=json.loads((args.assets/"config.json").read_text())
    tok=Tokenizer.from_file(str(args.assets/"tokenizer.json"))
    inputs = [x for c in cases for x in c["input_ids"]]
    digit = np.asarray([c["digit_position"] for c in cases for _ in range(2)])
    answer = np.asarray([len(x)-1 for x in inputs])
    roles = dict(digit=digit,unit=digit+1,nearby=digit-1,answer=answer,label=answer-2,colon=answer-1)
    if args.relay_positions:
        for name, pos in json.loads(args.relay_positions.read_text()).items():
            if name in roles:
                raise ValueError(f"{name} already defined")
            roles[name] = np.asarray([pos[c["case_id"]] for c in cases for _ in range(2)])
    for off in args.relay_offset:
        roles[f"offset_{off:+d}"] = digit+off
    token_roles = {name:[tok.decode([x[pos]],skip_special_tokens=False) for x,pos in zip(inputs,ps)]
                   for name,ps in roles.items()}
    for c in cases:
        a,b=c["input_ids"]
        assert len(a)==len(b) and [i for i,(u,v) in enumerate(zip(a,b)) if u!=v] == [c["digit_position"]]
        assert [x[c["digit_position"]] for x in (a,b)] == c["choice_tokens"]
    assert all(v.strip().casefold()=="duration" for v in token_roles["label"])
    assert all(v.strip()==":" for v in token_roles["colon"])
    for i,c in enumerate(cases):
        assert token_roles["unit"][2*i].strip().casefold()==c["unit"].casefold()
        assert token_roles["unit"][2*i]==token_roles["unit"][2*i+1]
    batch = np.arange(len(inputs))
    choices = np.asarray([c["choice_tokens"] for c in cases for _ in range(2)])
    recv = choices[batch,batch%2]
    donor = choices[batch,1-batch%2]
    prior = np.asarray([m for c in cases for m in c["clean_correct_minus_rival"]])
    def margin(logits):
        return logits[batch,recv]-logits[batch,donor]

    heads = tuple(range(cfg["num_attention_heads"]))
    cases_to_run = {}
    def add(name,*edge_spec):
        assert name not in cases_to_run
        cases_to_run[name] = edge_spec
    for target, source in [("answer","digit"),("answer","unit"),("answer","nearby"),
                           ("label","digit"),("colon","digit"),("answer","label"),("answer","colon")]:
        label = f"{source}_to_{target}"
        for layer in LAYERS:
            add(f"{label}_L{layer}", (layer, heads, target, source))
        add(f"{label}_L11+12", *((layer,heads,target,source) for layer in LAYERS))
    add("digit_and_unit_to_answer_L11+12", *((l,heads,"answer",k) for l in LAYERS for k in ("digit","unit")))
    add("digit_to_answer_and_colon_L11+12", *((l,heads,q,"digit") for l in LAYERS for q in ("answer","colon")))
    for name in (n for n in roles if n not in ("digit","unit","nearby","answer")):
        if not np.all((digit < roles[name]) & (roles[name] < answer)):
            raise ValueError(f"Relay {name} must be strictly after digit and before answer in every case")
        if name not in ("label","colon"):
            for layer in LAYERS:
                add(f"{name}_to_answer_L{layer}", (layer,heads,"answer",name))
                add(f"digit_to_{name}_L{layer}", (layer,heads,name,"digit"))
        add(f"relay_{name}_hypothesis_joint_L11_then_L12",
            (11,heads,name,"digit"),(12,heads,"answer",name))
    if not args.skip_heads:
        for layer in LAYERS:
            for head in heads:
                add(f"digit_to_answer_L{layer}_head{head}", (layer,(head,),"answer","digit"))

    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    with tempfile.TemporaryDirectory(prefix="duration-edge-block-") as temp:
        graph_path = Path(temp)/"blocked.onnx"
        print("Preparing hard-mask attention graph", flush=True)
        taps, manifest = graph(args.assets/"model.onnx",graph_path,cfg["vocab_size"])
        print("Loading intervention graph into ONNX Runtime", flush=True)
        session = ort.InferenceSession(str(graph_path),sess_options=options,providers=["CPUExecutionProvider"])
        graph_path.unlink()
        evaluate = run_cases(session,cfg,inputs,taps)
        clean,clean_prob,clean_assert=evaluate()
        clean_copy=evaluate(with_prob=False)
        identity_error=float(np.max(np.abs(clean-clean_copy)))
        assert identity_error==0
        baseline=margin(clean)
        reference_error=float(np.max(np.abs(baseline-prior)))
        assert reference_error<5e-5, (baseline,prior)
        assert np.all(baseline>0)
        clean_donor=margin(clean[batch^1])
        assert np.all(clean_donor<0)
        results=[]; detail=[]
        for label,specs in cases_to_run.items():
            edge_pos=[(l,hs,roles[q],roles[k]) for l,hs,q,k in specs]
            post,prob,checks=evaluate(edge_pos)
            outcome=margin(post)
            loss=(baseline-outcome)
            directional=loss/(baseline-clean_donor)
            # At the earliest patched layer, unrelated query/head rows are unchanged exactly,
            # while the changed query row redistributes its former edge mass over surviving keys.
            earliest=min(l for l,_,_,_ in specs)
            chosen=np.zeros(prob[earliest].shape,dtype=bool)
            for l,hs,q,k in edge_pos:
                if l == earliest:
                    for h in hs:
                        chosen[batch,h,q,k]=True
            touched=chosen.any(axis=-1)
            other_query_error=float(np.max(np.abs(prob[earliest][~touched]-clean_prob[earliest][~touched])))
            assert other_query_error<1e-7,(label,other_query_error)
            surviving=np.where(chosen[touched],0.0,clean_prob[earliest][touched])
            remaining=surviving.sum(axis=-1,keepdims=True)
            assert np.all(remaining>0),(label,remaining)
            expected=surviving/remaining
            redistribution_error=float(np.max(np.abs(prob[earliest][touched]-expected)))
            assert redistribution_error<2e-6,(label,redistribution_error)
            edge_probs=[
                dict(layer=l,heads=list(hs),query=q,key=k,
                     clean_mean=float(np.mean([clean_prob[l][batch,h,roles[q],roles[k]] for h in hs])),
                     clean_min=float(np.min([clean_prob[l][batch,h,roles[q],roles[k]] for h in hs])),
                     clean_max=float(np.max([clean_prob[l][batch,h,roles[q],roles[k]] for h in hs])),
                     intervened_max=float(np.max([prob[l][batch,h,roles[q],roles[k]] for h in hs])))
                for l,hs,q,k in specs
            ]
            row = dict(condition=label, n=len(loss), mean_margin_loss=float(loss.mean()),
                       median_margin_loss=float(np.median(loss)), mean_margin_after=float(outcome.mean()),
                       n_margin_reduced=int((loss>0).sum()), n_flip=int((outcome<0).sum()),
                       n_pairs_both_flip=int((outcome.reshape(-1,2)<0).all(axis=1).sum()),
                       n_pairs_any_flip=int((outcome.reshape(-1,2)<0).any(axis=1).sum()),
                       median_fraction_of_swap=float(np.median(directional)),
                       mean_fraction_of_swap=float(directional.mean()),
                       mean_absolute_logit_change=float(np.mean(np.abs(post-clean))),
                       early_untouched_probability_error=other_query_error,
                       early_renormalization_probability_error=redistribution_error,
                       head_edges=edge_probs,probability_checks=checks)
            results.append(row)
            for i,c in enumerate(cases):
                for arm in range(2):
                    ix=2*i+arm
                    detail.append(dict(condition=label,case_id=c["case_id"],amount=c["amounts"][arm],
                                       clean_margin=float(baseline[ix]),post_margin=float(outcome[ix]),
                                       margin_loss=float(loss[ix]),fraction_of_swap=float(directional[ix])))
            print(label, f"mean loss {loss.mean():+.4f}; flips {(outcome<0).sum()}/{len(loss)}", flush=True)
    summary = dict(interpretation="Hard -infinity masking at already-causally-masked pre-Softmax scores; surviving keys renormalize; this is not V zeroing.",
                   clean_reference_margin_absmax=reference_error,no_op_full_vocab_max=identity_error,
                   baseline_mean_margin=float(baseline.mean()),baseline_margins=baseline.tolist(),
                   n_clean_pairs=len(cases), n_clean_arms=len(baseline), prob_checks_clean=clean_assert,
                   graph_hooks=manifest,token_roles=token_roles,conditions=results)
    (args.out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    for filename, rows in [("per_arm.csv",detail),("conditions.csv",results)]:
        keys=[key for key,v in rows[0].items() if not isinstance(v,(list,dict))]
        with (args.out/filename).open("w",newline="") as output:
            writer=csv.DictWriter(output,fieldnames=keys,extrasaction="ignore");writer.writeheader()
            writer.writerows(rows)


if __name__=="__main__":
    main()
